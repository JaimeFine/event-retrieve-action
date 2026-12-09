"""Frozen development selection criteria and case order."""
from fractions import Fraction
import json
from pathlib import Path


SEEDS = {'medium': tuple(range(7241100, 7241104)), 'extreme': tuple(range(9241100, 9241104))}
CONFIGS = tuple((h, w) for h in (10, 20, 40) for w in ('0.1', '0.2'))
STEPS = 2000
MANIFEST_SHA = '24c02fdb716452bfe384d80975e2a099c8a2459cd913dfabdc710f1867392f5a'


def plan():
    return dict(unscored=True, proposed_manifest_sha256=MANIFEST_SHA, horizon_steps=STEPS,
                selection=['lowest any-collision incidence', 'highest goal rate',
                           'highest mean all-episode dense score', 'shorter horizon', 'lower control weight'],
                cases=[dict(seed=s, difficulty=d, horizon=h, weight=w)
                       for h, w in CONFIGS for d, seeds in SEEDS.items() for s in seeds])


def write_plan(path):
    with Path(path).open('x', encoding='ascii') as output:
        json.dump(plan(), output, sort_keys=True, indent=2)
        output.write('\n')


def key(row):
    return row['horizon'], row['weight'], row['seed']


def select(results):
    expected = {key(row): row for row in plan()['cases']}
    observed = {}
    for row in results:
        cell = key(row)
        if (cell not in expected or cell in observed or row.get('unscored') is not True
                or row.get('difficulty') != expected[cell]['difficulty']
                or row.get('termination') not in ('horizon', 'goal_reached')
                or not 1 <= row['frames'] <= STEPS
                or (row['termination'] == 'horizon' and row['frames'] != STEPS)):
            raise ValueError('invalid or duplicate development result')
        decisions, warnings, collisions = (row[n] for n in ('decision_count', 'warning_count', 'collision_count'))
        if any(type(v) is not int or not 0 <= v <= row['frames'] for v in (decisions, warnings, collisions)) or warnings + collisions > row['frames']:
            raise ValueError('invalid development counters')
        if type(row.get('any_collision')) is not bool or (collisions and not row['any_collision']):
            raise ValueError('invalid all-frame collision flag')
        observed[cell] = (row['any_collision'], row['termination'] == 'goal_reached',
                          Fraction(decisions - warnings - collisions, max(1, decisions)))
    if observed.keys() != expected.keys():
        raise ValueError('all 48 complete development results are required')

    def rank(config):
        values = [v for cell, v in observed.items() if cell[:2] == config]
        collisions, goals, dense = map(sum, zip(*values))
        return collisions, -goals, -dense, config[0], Fraction(config[1])

    return min(CONFIGS, key=rank)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    write_plan(parser.parse_args().output)
