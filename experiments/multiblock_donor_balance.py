"""Describe the color balance and donor reuse of each matching rule."""

from itertools import combinations

from experiments.multiblock_regional_colors import MATCHES, rgb_rms_distances


def balance_shapes(rows, donors):
    return (
        {f'distance/{rule}/{metric}': (rows, donors) for rule in MATCHES for metric in MATCHES}
        | {f'overlap/{first}/{second}': (rows, 1) for first, second in combinations(MATCHES, 2)}
        | {f'reuse/{rule}': (rows, 1) for rule in MATCHES}
    )


def donor_balance(descriptors, matches):
    balance = {}
    for rule in MATCHES:
        offsets = matches[rule]
        for metric in MATCHES:
            balance[f'distance/{rule}/{metric}'] = rgb_rms_distances(descriptors[metric], offsets)
        counts = offsets.flatten().bincount(minlength=len(offsets))
        balance[f'reuse/{rule}'] = counts.double().unsqueeze(1)
    for first, second in combinations(MATCHES, 2):
        shared = (matches[first][:, :, None] == matches[second][:, None, :]).any(dim=2)
        balance[f'overlap/{first}/{second}'] = shared.double().mean(dim=1, keepdim=True)
    return balance


def summarize_balance(values):
    result = dict(distances={}, overlap={}, reuse={})
    for key, entries in values.items():
        kind, rule, *metric = key.split('/')
        if kind == 'distance':
            distance = entries.flatten()
            result['distances'].setdefault(rule, {})[metric[0]] = dict(
                mean=float(distance.mean()), p90=float(distance.quantile(.9)))
        elif kind == 'overlap':
            result['overlap'][f'{rule}/{metric[0]}'] = float(entries.mean())
        else:
            result['reuse'][rule] = dict(distinct=int((entries > 0).sum()), most_used=int(entries.max()))
    return result
