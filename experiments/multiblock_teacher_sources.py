"""Verify the November 25 checkpoint pairs without training any missing arm."""

from pathlib import Path

from jepa_lab.embeddings import random_encoder
from jepa_lab.model import ModelConfig
from jepa_lab.objective_run import file_sha
from jepa_lab.variants.multiblock_pair import verify_pair
from jepa_lab.variants.multiblock_train import _model_digest

from experiments.run_multiblock_position_20261125 import declared_specs


def reopen_teacher_sources(data, selection, directory, protocol, published):
    if (published['manifest_sha256'] != data.manifest['manifest_sha256']
            or published['selection_sha256'] != selection['selection_sha256']
            or published['code_sha256'] != protocol['code_sha256']):
        raise ValueError('Published pilot inputs differ from the declared checkpoint pairs')
    specs = tuple(declared_specs(protocol, data, selection))
    receipts = {row['seed']: row['training'] for row in published['seed_results']}
    if len(published['seed_results']) != len(specs) or set(receipts) != {seed for seed, _ in specs}:
        raise ValueError('Published pilot must have one training receipt for each declared seed')
    directory = Path(directory)
    for seed, spec in specs:
        checksums = receipts[seed]['checkpoint_sha256']
        if set(checksums) != set(spec['arms']):
            raise ValueError('Published checkpoint arms differ from the declaration')
        for arm, expected in checksums.items():
            if file_sha(directory / f'seed-{seed}' / f'{arm}.pt') != expected:
                raise ValueError(f'Checkpoint differs from published digest for {seed}/{arm}')

    models = {}
    for seed, spec in specs:
        arms, verified = verify_pair(data, directory / f'seed-{seed}', spec)
        if verified != receipts[seed]:
            raise ValueError('Reopened checkpoint pair differs from its published training receipt')
        initial = random_encoder(ModelConfig(**spec['config']), seed)
        if _model_digest(initial) != verified['initial_state_sha256']:
            raise ValueError('Random source differs from the matched initialization')
        models.update({f'{seed}/{name}': model for name, (model, _, _) in arms.items()})
        models[f'{seed}/random'] = initial
    return models
