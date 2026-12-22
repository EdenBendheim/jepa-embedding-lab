"""Show what the masked predictor and full-image teacher each receive."""

import argparse
import json

import torch

from jepa_lab.masking import block_mask
from jepa_lab.model import JEPA, ModelConfig
from jepa_lab.train import synthetic_batch


@torch.inference_mode()
def demonstrate(seed=29):
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError('Use a nonnegative 63-bit seed')
    config = ModelConfig(rows=4, cols=4, embedding_dim=16, encoder_depth=1)
    mask = block_mask(config.rows, config.cols, seed=seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = JEPA(config).eval()
        patches = synthetic_batch(config, 1, torch.Generator().manual_seed(seed))
        target_changed = patches.clone()
        target_changed[:, list(mask.target)] += 2
        context_changed = patches.clone()
        context_changed[:, mask.context[0]] += 2
        prediction, teacher = model(patches, mask.context, mask.target)
        hidden_prediction, hidden_teacher = model(target_changed, mask.context, mask.target)
        visible_prediction, visible_teacher = model(context_changed, mask.context, mask.target)

    def difference(predicted, target):
        return dict(predictor_max_change=float((prediction - predicted).abs().max()),
                    teacher_max_change=float((teacher - target).abs().max()))

    return dict(seed=seed, mask=mask.render(), prediction_shape=list(prediction.shape),
                teacher_shape=list(teacher.shape), modified_context_patch=mask.context[0],
                interventions=dict(target_patches=difference(hidden_prediction, hidden_teacher),
                                   visible_patch=difference(visible_prediction, visible_teacher)),
                condition='Seeded untrained model on generated spatial patterns')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=29)
    args = parser.parse_args()
    torch.set_num_threads(1)
    try:
        report = demonstrate(args.seed)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
