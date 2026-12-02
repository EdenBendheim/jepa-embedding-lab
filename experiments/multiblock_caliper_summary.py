"""Summarize losses on common fitting anchors and paired view contrasts."""

from statistics import mean

from experiments.multiblock_caliper_panel import VIEWS


def distribution(values):
    return dict(mean=float(values.mean()), fraction_positive=float((values > 0).double().mean()))


def view_means(errors, support):
    if not support.any():
        raise ValueError('The report needs at least one supported fitting row')
    results = {}
    for key, matrix in errors.items():
        if matrix[:, ~support].count_nonzero():
            raise ValueError('Unsupported rows must not carry model errors')
        model, view = key.rsplit('/', 1)
        results.setdefault(model, {})[view] = matrix[:, support].mean(dim=0)
    if not results or any(set(views) != set(VIEWS) for views in results.values()):
        raise ValueError('All models must have the same three aligned views')
    return results


def arm_means(seed_scores, select):
    arms = {}
    for model, scores in seed_scores.items():
        _, arm = model.split('/', 1)
        arms.setdefault(arm, []).append(select(scores))
    return {arm: {view: mean(run[view] for run in runs) for view in runs[0]}
            for arm, runs in arms.items()}


def summarize_errors(means):
    seed_scores = {}
    for model, views in means.items():
        scores, pair_effects = {}, {}
        for view, matrix in views.items():
            own = matrix[:, 0]
            near, far = matrix[:, 1:].chunk(2, dim=1)
            effect = (far - near).mean(dim=1)
            pair_effects[view] = effect
            scores[view] = dict(own_mean=float(own.mean()),
                                near_minus_own=distribution(near.mean(dim=1) - own),
                                far_minus_own=distribution(far.mean(dim=1) - own),
                                far_minus_near=distribution(effect))
        scores['relative_to_original'] = {
            view: distribution(effect - pair_effects['original'])
            for view, effect in pair_effects.items() if view != 'original'
        }
        seed_scores[model] = scores
    return dict(seed_scores=seed_scores, arm_far_minus_near=arm_means(
        seed_scores, lambda scores: {view: scores[view]['far_minus_near']['mean'] for view in VIEWS}))
