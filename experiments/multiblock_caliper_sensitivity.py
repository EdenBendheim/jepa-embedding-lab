"""Recompute pair effects where global distances or donor classes agree more closely."""

from experiments.multiblock_caliper_balance import color_distances
from experiments.multiblock_caliper_panel import VIEWS
from experiments.multiblock_caliper_summary import arm_means, distribution


def summarize_sensitivities(means, balance, *, tight_radius):
    support = balance['support'] == 1
    _, distances = color_distances(balance, support)
    donor_labels = balance['labels'][balance['offsets'][support].long()]
    subsets = {
        'tight_global_radius': (distances[..., 1] - distances[..., 0]).abs() <= tight_radius,
        'same_donor_class': donor_labels[..., 1] == donor_labels[..., 0],
    }
    reports = {}
    for name, eligible in subsets.items():
        counts = eligible.sum(dim=1)
        included = counts > 0
        report = dict(pairs=int(counts.sum()), anchors=int(included.sum()))
        if included.any():
            seeds = {}
            for model, views in means.items():
                seeds[model] = {}
                for view in VIEWS:
                    near, far = views[view][:, 1:].chunk(2, dim=1)
                    totals = ((far - near) * eligible).sum(dim=1)
                    seeds[model][view] = distribution(totals[included] / counts[included])
            report.update(seed_scores=seeds, arm_far_minus_near=arm_means(
                seeds, lambda scores: {view: stats['mean'] for view, stats in scores.items()}))
        reports[name] = report
    return reports
