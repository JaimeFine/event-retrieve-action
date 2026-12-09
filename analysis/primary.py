"""Recompute the two primary comparisons from separately supplied episode CSV files."""
import argparse
import csv
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_CODE = ROOT / "experiments" / "code"
sys.path.insert(0, str(EXPERIMENT_CODE / 'scored_eval'))
from metrics import score


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


def five_seed(rows):
    campaign = module('era_campaign_protocol', EXPERIMENT_CODE / 'five_seed_campaign/campaign.py')
    calculator = module('era_paired_calculator', EXPERIMENT_CODE / '48h_preparation/plan.py')
    manifest = json.loads((ROOT / 'protocols/five_seed.json').read_bytes())
    protocol = dict(option='training', seeds=manifest['seeds'], arms=campaign.ARMS,
                    scenarios=campaign.PANEL)
    return calculator.analyze(protocol, rows)


def clustering(rows):
    protocol = json.loads((ROOT / 'protocols/clustering.json').read_bytes())
    interval = protocol['analysis']['interval']
    arms = ('era_ep100', 'era_ep100_all_survivors')
    indexed = {(r['difficulty'], int(r['scenario'])): r for r in rows}
    expected = [(case['difficulty'], case['scenario']) for case in protocol['schedule']]
    if len(indexed) != len(rows) or set(indexed) != set(expected):
        raise ValueError('Missing, duplicate, or unexpected scenario pair')
    rng = np.random.Generator(np.random.PCG64(interval['seed']))
    result = {}
    for difficulty in ('medium', 'extreme'):
        differences = []
        for key in expected:
            if key[0] == difficulty:
                row = indexed[key]
                values = [score(*(int(row[f'{arm}_{field}_count']) for field in
                                 ('decision', 'warning', 'collision'))) for arm in arms]
                differences.append(values[0] - values[1])
        values = np.asarray(differences)
        draws = rng.integers(len(values), size=(interval['replicates'], len(values)))
        tail = 50 * (1 - interval['confidence'])
        ci = np.percentile(values[draws].mean(axis=1), [tail, 100-tail], method='linear')
        result[difficulty] = dict(paired_mean_difference=float(values.mean()),
                                  percentile_95=ci.tolist())
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', choices=['five-seed', 'clustering'])
    parser.add_argument('csv', type=Path)
    args = parser.parse_args()
    with args.csv.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    print(json.dumps((five_seed if args.study == 'five-seed' else clustering)(rows), indent=2))
