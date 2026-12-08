"""Archived score and paired descriptive analysis."""
from statistics import mean, stdev

ARMS = ('era_ep100', 'bc_il', 'plain_latent_1nn', 'era_ep100_filter_off')
LEVELS = ('medium', 'extreme')


def score(decisions, warnings, collisions):
    if any(type(n) is not int or n < 0 for n in (decisions, warnings, collisions)):
        raise ValueError('expected nonnegative integer episode counters')
    return (decisions - warnings - collisions) / max(1, decisions)


def sign_flip(differences, draws, seed):
    """Two-sided absolute sum test, equivalent to absolute mean at fixed n."""
    import numpy as np
    values = np.asarray(differences, dtype=float)
    values = values[values != 0]
    if not values.size:
        return 1.0
    observed = abs(values.sum())
    tolerance = 8 * np.finfo(float).eps * np.abs(values).sum()
    exact = values.size <= 16
    total = (1 << values.size) if exact else draws
    rng = np.random.Generator(np.random.PCG64(seed))
    hits = 0
    for start in range(0, total, 1024):
        count = min(1024, total - start)
        if exact:
            bits = (np.arange(start, start + count)[:, None] >> np.arange(values.size)) & 1
        else:
            bits = rng.integers(2, size=(count, values.size), dtype=np.int8)
        sums = ((2 * bits - 1) * values).sum(axis=1)
        hits += int(np.count_nonzero(np.abs(sums) >= observed - tolerance))
    return hits / total if exact else (hits + 1) / (total + 1)


def holm_two(pvalues):
    first, second = sorted(range(2), key=pvalues.__getitem__)
    adjusted = [0., 0.]
    adjusted[first] = min(1., 2 * pvalues[first])
    adjusted[second] = max(adjusted[first], pvalues[second])
    return adjusted


def aggregate(rows, expected=None, analysis=None):
    groups = {level: {} for level in LEVELS}
    for row in rows:
        cases = groups[row['difficulty']]
        arms = cases.setdefault(row['scenario'], {})
        arm = row['arm']
        if arm in arms:
            raise ValueError(f'duplicate episode {row["difficulty"]}/{row["scenario"]}/{arm}')
        arms[arm] = row['score']
    result = {}
    for level, cases in groups.items():
        ids = sorted(set(cases) | (set(expected[level]) if expected else set()))
        paired, missing = [], []
        for scenario in ids:
            arms = cases.get(scenario, {})
            if all(arm in arms for arm in ARMS[:2]):
                paired.append(dict(scenario=scenario, difference=arms[ARMS[0]] - arms[ARMS[1]]))
            else:
                missing.append(scenario)
        differences = [p['difference'] for p in paired]
        means = {}
        for arm in ARMS:
            values = [case[arm] for case in cases.values() if arm in case]
            means[arm] = dict(episodes=len(values), mean=mean(values) if values else None,
                              sample_sd=stdev(values) if len(values) > 1 else None)
        result[level] = dict(pairs=paired, missing_pairs=missing, by_arm=means,
                             mean_difference=mean(differences) if differences else None,
                             sample_sd=stdev(differences) if len(differences) > 1 else None)
        result[level].update(paired_sign_flip_p=None, holm_adjusted_p=None)
        if analysis and differences and not missing:
            import numpy as np
            rng = np.random.Generator(np.random.PCG64(analysis['bootstrap_seed']))
            values = np.asarray(differences)
            picks = rng.integers(len(values), size=(analysis['replicates'], len(values)))
            alpha = (1 - analysis['confidence']) / 2
            result[level]['percentile_interval'] = np.quantile(
                values[picks].mean(axis=1), [alpha, 1-alpha], method='linear').tolist()
            if 'sign_flip_draws' in analysis and len(differences) >= 2:
                result[level]['paired_sign_flip_p'] = sign_flip(
                    differences, analysis['sign_flip_draws'], analysis['sign_flip_seeds'][level])
    family = [result[level]['paired_sign_flip_p'] for level in LEVELS]
    if all(p is not None for p in family):
        for level, adjusted in zip(LEVELS, holm_two(family)):
            result[level]['holm_adjusted_p'] = adjusted
    return result
