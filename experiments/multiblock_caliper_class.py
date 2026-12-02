"""Compare anchor-weighted and class-balanced effects on common support."""

from experiments.multiblock_caliper_panel import VIEWS
from experiments.multiblock_caliper_summary import arm_means


def summarize_by_anchor_class(means, balance):
    support = balance['support'] == 1
    labels = balance['labels']
    if not (labels == labels.long()).all() or (labels < 0).any() or (labels > 9).any():
        raise ValueError('Use integer CIFAR-10 class labels')
    classes = labels[support].long()
    present = classes.unique()
    if not len(present):
        raise ValueError('The class audit needs at least one supported anchor')
    groups = classes[:, None] == present
    weights = groups.double() / groups.sum(dim=0)
    seed_scores = {}
    for model, views in means.items():
        seed_scores[model] = {}
        for view in VIEWS:
            near, far = views[view][:, 1:].chunk(2, dim=1)
            effects = (far - near).mean(dim=1).double()
            class_means = effects @ weights
            seed_scores[model][view] = dict(
                per_class=dict(zip(map(str, present.tolist()), class_means.tolist(), strict=True)),
                macro_mean=float(class_means.mean()))
    return dict(represented_classes=present.tolist(), seed_scores=seed_scores,
                arm_macro_far_minus_near=arm_means(
                    seed_scores, lambda scores: {view: stats['macro_mean'] for view, stats in scores.items()}))
