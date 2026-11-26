"""Bounded CPU multi-block training with exact, recipe-bound resume."""

import argparse
from dataclasses import asdict
import hashlib
import io
import json
import math
from pathlib import Path
import platform
from time import perf_counter_ns

import torch
from torch.nn import functional as F

from ..cifar10 import patchify_rgb
from ..cifar10_train import atomic_checkpoint
from ..embeddings import rgb_config
from ..model import JEPA, ModelConfig
from ..train import embedding_stats, synthetic_batch
from .cifar_batches import CifarTrainingData
from .multiblock_masks import multi_block_mask
from .multiblock_model import multi_block_forward
from .multiblock_position import POSITION_MARGIN, POSITION_WEIGHT, block_position_terms


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _sources():
    root = Path(__file__).resolve().parent.parent
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob('*.py'))}


def _model_digest(model):
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode())
        digest.update(tensor.contiguous().numpy().tobytes())
    return digest.hexdigest()


def _masks(config, settings, step):
    return [multi_block_mask(config.rows, config.cols, **settings['mask'],
            seed=(settings['seed'] + step*settings['batch_size'] + image) % (2**63))
            for image in range(settings['batch_size'])]


def _mask_digest(masks):
    return _digest([dict(context=mask.context, blocks=mask.blocks, unused=mask.unused) for mask in masks])


def _recipe(*, batch_size, seed, blocks, target_rows, target_cols, context_fraction,
            learning_rate, momentum, config, training_data, predictor_grouping='separate', position_contrast=False):
    if (type(batch_size) is not int or not 1 <= batch_size <= 8 or type(seed) is not int or not 0 <= seed < 2**63
            or type(learning_rate) not in (int, float) or not math.isfinite(learning_rate)
            or not 0 < learning_rate <= .1 or type(momentum) not in (int, float)
            or not math.isfinite(momentum) or not 0 <= momentum <= 1 or torch.get_num_threads() != 1):
        raise ValueError('Use batch 1-8, valid seed/rates and one CPU thread')
    if training_data is not None and not isinstance(training_data, CifarTrainingData):
        raise ValueError('Pass verified CIFAR-10 training data')
    if predictor_grouping not in ('separate', 'joint'):
        raise ValueError('Choose separate or joint predictor grouping')
    config = ModelConfig(patch_dim=48 if training_data is not None else 4) if config is None else config
    if (not isinstance(config, ModelConfig) or config.rows*config.cols > 64 or config.patch_dim > 48
            or not 8 <= config.embedding_dim <= 64 or config.heads > 8
            or config.encoder_depth > 2 or config.predictor_depth > 2):
        raise ValueError('Multi-block training allows <=64 patches, patch width <=48 and embedding width 8-64, depths <=2')
    if training_data is not None:
        rgb_config(config)
    settings = dict(seed=seed, batch_size=batch_size, learning_rate=learning_rate, momentum=momentum,
        mask=dict(blocks=blocks, target_rows=target_rows, target_cols=target_cols, context_fraction=context_fraction),
        sampler='disjoint_target_tiles_v1', optimizer='AdamW, weight_decay=.01', gradient_clip_norm=1.,
        loss='mean SmoothL1 over images, equal-sized blocks, tokens and channels')
    if predictor_grouping != 'separate':
        settings['predictor_grouping'] = predictor_grouping
    if type(position_contrast) is not bool:
        raise ValueError('position_contrast must be a boolean')
    if position_contrast:
        if type(blocks) is not int or blocks < 2:
            raise ValueError('Position contrast requires at least two target blocks')
        settings['position_objective'] = dict(kind='cyclic_target_block_margin_v1',
                                              margin=POSITION_MARGIN, weight=POSITION_WEIGHT)
    _masks(config, settings, 0)  # Validate the recipe before model allocation or checkpoint writes.
    identity = dict(format_version=1, kind='synthetic_multiblock_v1', config=asdict(config), settings=settings,
        runtime=dict(torch=str(torch.__version__), python=platform.python_version(), cpu_threads=1), code_sha256=_sources())
    if training_data is not None:
        identity.update(kind='cifar10_multiblock_v1', dataset='CIFAR-10',
                        manifest_sha256=training_data.manifest['manifest_sha256'])
    return config, identity


def _read_checkpoint(path, *, expected_sha256=None):
    with Path(path).open('rb') as stream:
        payload = stream.read(64*1024*1024+1)
    if len(payload) > 64*1024*1024:
        raise ValueError('Multi-block checkpoint exceeds 64 MiB')
    checksum = hashlib.sha256(payload).hexdigest()
    if expected_sha256 is not None and checksum != expected_sha256:
        raise ValueError('Multi-block checkpoint checksum differs')
    return checksum, torch.load(io.BytesIO(payload), map_location='cpu', weights_only=True)


def _validate_history(saved, identity, config):
    fields = set(identity) | {'step', 'model', 'optimizer', 'data_rng', 'torch_rng', 'history'}
    if identity['kind'] == 'cifar10_multiblock_v1':
        fields.add('initial_state_sha256')
    if (not isinstance(saved, dict) or set(saved) != fields
            or any(saved[key] != value for key, value in identity.items())
            or type(saved['step']) is not int or not 1 <= saved['step'] <= 1000
            or not isinstance(saved['history'], list) or len(saved['history']) != saved['step']):
        raise ValueError('Checkpoint variant, model, recipe, runtime, source or journal range differs')
    history = saved['history']
    objective = identity['settings'].get('position_objective')
    position_fields = {'prediction_loss', 'position_margin_loss', 'position_distance_gap'}
    for step, row in enumerate(history, 1):
        if (not isinstance(row, dict) or type(row.get('step')) is not int or row['step'] != step
                or row.get('mask_sha256') != _mask_digest(_masks(config, identity['settings'], step-1))):
            raise ValueError('Checkpoint journal differs from its deterministic mask schedule')
        present = position_fields.intersection(row)
        if objective is None:
            if present:
                raise ValueError('Checkpoint journal contains undeclared position diagnostics')
            continue
        if present != position_fields or any(type(row.get(key)) not in (int, float)
                or not math.isfinite(row[key]) for key in position_fields | {'loss'}):
            raise ValueError('Checkpoint journal is missing finite position diagnostics')
        prediction, margin = row['prediction_loss'], row['position_margin_loss']
        if min(prediction, margin) < 0 or not math.isclose(
                row['loss'], prediction + objective['weight'] * margin, rel_tol=1e-6, abs_tol=1e-7):
            raise ValueError('Checkpoint journal position loss differs from its declared objective')
    json.dumps(history, allow_nan=False)
    return list(history)


def _public_sampler(data, settings, history, saved):
    generator = data.replay_sampling(history, seed=settings['seed'], batch_size=settings['batch_size'])
    if saved is not None and saved['data_rng'] != generator.getstate():
        raise ValueError('Checkpoint sampling RNG differs from its observed image order')
    return generator


def train_multiblock(*, steps=10, batch_size=4, seed=29, blocks=2, target_rows=2, target_cols=2,
                     context_fraction=.75, learning_rate=.001, momentum=.99, config=None,
                     checkpoint=None, resume=None, training_data=None, predictor_grouping='separate',
                     measure_steps=False, position_contrast=False):
    if type(steps) is not int or not 1 <= steps <= 100:
        raise ValueError('Use 1-100 additional multi-block training steps')
    if type(measure_steps) is not bool:
        raise ValueError('measure_steps must be a boolean')
    config, identity = _recipe(batch_size=batch_size, seed=seed, blocks=blocks, target_rows=target_rows,
        target_cols=target_cols, context_fraction=context_fraction, learning_rate=learning_rate,
        momentum=momentum, config=config, training_data=training_data, predictor_grouping=predictor_grouping,
        position_contrast=position_contrast)
    settings = identity['settings']
    start, history, saved = 0, [], None
    if checkpoint is not None and Path(checkpoint).exists() and (resume is None or Path(checkpoint).resolve() != Path(resume).resolve()):
        raise ValueError('Checkpoint destination already exists; resume it or choose a new path')
    if resume is not None:
        _, saved = _read_checkpoint(resume)
        history = _validate_history(saved, identity, config)
        start = saved['step']
    if start + steps > 1000:
        raise ValueError('Multi-block checkpoint trajectory is bounded to 1000 total steps')
    if training_data is None:
        generator = torch.Generator().manual_seed(seed)
    else:
        generator = _public_sampler(training_data, settings, history, saved)
    initial_count = len(history)
    timings = []
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = JEPA(config).train()
        initial_state = {} if training_data is None else dict(initial_state_sha256=_model_digest(model))
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                     lr=learning_rate, weight_decay=.01)
        if saved is not None:
            try:
                if any(saved[key] != value for key, value in initial_state.items()):
                    raise ValueError('Saved initialization differs from the declared seed and architecture')
                if saved['optimizer']['param_groups'] != optimizer.state_dict()['param_groups']:
                    raise ValueError('Saved optimizer settings differ from the declared recipe')
                model.load_state_dict(saved['model'])
                optimizer.load_state_dict(saved['optimizer'])
                if training_data is None:
                    generator.set_state(saved['data_rng'])
                torch.set_rng_state(saved['torch_rng'])
            except (ValueError, TypeError, RuntimeError, KeyError) as exc:
                raise ValueError('Invalid multi-block model, optimizer or RNG state') from exc
        for step in range(start, start+steps):
            if measure_steps:
                batch_start = perf_counter_ns()
            if training_data is None:
                patches = synthetic_batch(config, batch_size, generator)
            else:
                indices = generator.sample(training_data.indices, batch_size)
                images, _ = training_data.read(indices)
                patches = patchify_rgb(images)
            masks = _masks(config, settings, step)
            if measure_steps:
                update_start = perf_counter_ns()
            optimizer.zero_grad(set_to_none=True)
            predictions, targets = multi_block_forward(model, patches, masks, predictor_grouping=predictor_grouping)
            if position_contrast:
                terms = block_position_terms(predictions, targets)
                loss = terms.pop('loss')
            else:
                loss = F.smooth_l1_loss(predictions, targets)
            if not torch.isfinite(loss):
                raise ValueError('Multi-block loss is not finite')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad),
                                                  1., error_if_nonfinite=True)
            optimizer.step()
            model.update_target(momentum)
            if measure_steps:
                diagnostics_start = perf_counter_ns()
            block_losses = F.smooth_l1_loss(predictions.detach(), targets, reduction='none').mean(dim=(0, 2, 3))
            row = dict(step=step+1, loss=float(loss.detach()), block_losses=block_losses.tolist(),
                gradient_norm=float(norm), mask_sha256=_mask_digest(masks), context_tokens=len(masks[0].context),
                target_tokens_per_image=sum(len(block) for block in masks[0].blocks),
                predictor_passes=blocks if predictor_grouping == 'separate' else 1,
                prediction=embedding_stats(predictions), target=embedding_stats(targets))
            if position_contrast:
                row.update({name: float(value.detach()) for name, value in terms.items()})
            if training_data is not None:
                row['train_indices'] = indices
            json.dumps(row, allow_nan=False)
            history.append(row)
            if measure_steps:
                timings.append(dict(step=step+1, batch_ns=update_start-batch_start,
                    update_ns=diagnostics_start-update_start, diagnostics_ns=perf_counter_ns()-diagnostics_start))
        if checkpoint is not None:
            data_rng = generator.get_state() if training_data is None else generator.getstate()
            atomic_checkpoint(Path(checkpoint), dict(identity | initial_state, step=start+steps, model=model.state_dict(),
                optimizer=optimizer.state_dict(), data_rng=data_rng,
                torch_rng=torch.get_rng_state(), history=history))
    result = dict(dataset='synthetic spatial patterns', config=identity['config'], settings=settings,
        runtime=identity['runtime'], start_step=start, completed_step=start+steps, history=history[initial_count:],
        limitation='Synthetic execution/resume check only; no public-data training or embedding-quality result. '
                   'Multiple predictor passes change compute; equal steps do not imply equal budget.')
    if training_data is not None:
        result.update(dataset='CIFAR-10', manifest_sha256=identity['manifest_sha256'],
                      limitation='Training-only execution. Embedding quality requires downstream evaluation. '
                                 'Predictor computation varies with the number and size of blocks.')
    if measure_steps:
        result['timings'] = timings
        result.update(initial_state)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=10, help='Additional optimizer updates')
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--seed', type=int, default=29)
    parser.add_argument('--blocks', type=int, default=2)
    parser.add_argument('--predictor-grouping', choices=('separate', 'joint'), default='separate')
    parser.add_argument('--position-contrast', action='store_true',
                        help='Add a same-image target-block margin (requires at least two blocks)')
    parser.add_argument('--measure-steps', action='store_true', help='Report phase timings outside the checkpoint')
    parser.add_argument('--target-rows', type=int, default=2)
    parser.add_argument('--target-cols', type=int, default=2)
    parser.add_argument('--context-fraction', type=float, default=.75)
    parser.add_argument('--learning-rate', type=float, default=.001)
    parser.add_argument('--momentum', type=float, default=.99)
    parser.add_argument('--cifar-root', type=Path, help='Local CIFAR-10 binary directory')
    parser.add_argument('--manifest', type=Path, help='Fixed CIFAR-10 manifest, required with --cifar-root')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--output', type=Path, help='Local aggregate metrics JSON, outside checkpoint destinations')
    args = parser.parse_args()
    torch.set_num_threads(1)
    try:
        if (args.cifar_root is None) != (args.manifest is None):
            raise ValueError('Specify --cifar-root and --manifest together')
        if args.output and any(args.output.resolve() == path.resolve() for path in (args.resume, args.checkpoint) if path):
            raise ValueError('Metrics output cannot overwrite a checkpoint')
        training_data = None
        if args.cifar_root is not None:
            for destination in (args.checkpoint, args.output):
                if destination is not None and (destination.resolve() == args.manifest.resolve()
                        or destination.resolve().is_relative_to(args.cifar_root.resolve())):
                    raise ValueError('Write checkpoints and metrics outside the CIFAR-10 inputs')
            training_data = CifarTrainingData(args.cifar_root, args.manifest)
        result = train_multiblock(training_data=training_data,
            **{k: v for k, v in vars(args).items() if k not in ('output', 'cifar_root', 'manifest')})
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError, RuntimeError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
