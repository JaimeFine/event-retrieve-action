"""Scenario-paired descriptive estimates from verified external receipts."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from protocol import canonical, paired, schedule, sha

CORE_SCORES = 'dd18351a7bd7520412f9b7d2cc9d56d465d5a191a6475c269c4dcce470130166'


def report(rows, core, analysis):
    differences, missing = paired([(r['difficulty'],r['scenario'],r['score']) for r in rows], core, schedule())
    result = {}
    for difficulty in ('medium', 'extreme'):
        group = [r for r in rows if r['difficulty']==difficulty]
        diff = np.asarray([score for level,_,score in differences if level==difficulty])
        missing_ids = [seed for level,seed in missing if level==difficulty]
        totals = Counter()
        for row in group:
            totals.update(row['counters'])
        frames = sum(r['frames'] for r in group)
        def rate(numerator, denominator):
            return numerator / denominator if denominator else None
        ci = None
        if len(diff)>1:
            rng = np.random.Generator(np.random.PCG64(analysis['seed']))
            indices = rng.integers(len(diff), size=(analysis['replicates'],len(diff)))
            tail = (1-analysis['confidence'])/2
            ci = np.quantile(diff[indices].mean(axis=1),[tail,1-tail],method='linear').tolist()
        result[difficulty] = dict(
            episodes=len(group), goals=sum(r['termination']=='goal_reached' for r in group),
            warnings=sum(r['warnings'] for r in group), collisions=sum(r['collisions'] for r in group),
            any_collision_episodes=sum(r['counters'].get('all_frame_collisions',0)>0 for r in group),
            dense_mean=mean(r['score'] for r in group) if group else None,
            dense_sample_sd=stdev(r['score'] for r in group) if len(group)>1 else None,
            frames=frames, diagnostic_counts=dict(totals),
            fallback_frame_rate=rate(totals['fallback_steps'],frames) if 'fallback_steps' in totals else None,
            deadline_frame_rate=rate(totals['deadline_misses'],frames) if 'deadline_misses' in totals else None,
            shield_intervention_per_call=rate(totals['shield_interventions'],totals['shield_calls']),
            shield_failure_per_call=rate(totals['shield_failures'],totals['shield_calls']),
            matched=len(diff), missing_ids=missing_ids, paired_mean=float(diff.mean()) if len(diff) else None,
            paired_95_percentile_interval=ci, interval_scope='available pairs' if missing_ids else 'all pairs')
    return result


def load_external(root, manifest, refs):
    from bridge import Attempt, component
    from external_runner import validate
    from runner import read
    expected = set(schedule())
    observed = {(p.parent.parent.name,int(p.parent.name)):p for p in root.glob('*/*/complete.json')}
    if observed.keys() - expected:
        raise ValueError('unexpected scored case receipt')
    result = []
    for (level,seed), receipt in sorted(observed.items()):
        r = read(receipt)
        attempt = Attempt(receipt.parent / component(r['attempt']))
        actual = validate(attempt,manifest,level,seed,refs[level,seed])
        if r != dict(actual,wall_seconds=r['wall_seconds']):
            raise ValueError('completion receipt changed')
        result.append(read(attempt.path/'episode.json'))
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for field in ('root','manifest','references','core','output'):
        p.add_argument('--'+field,required=True,type=lambda x:Path(x).absolute())
    args = p.parse_args()
    if sha(args.core) != CORE_SCORES:
        raise ValueError('core score file differs from archive')
    core = [(r['difficulty'],r['scenario'],r['score'])
            for r in json.loads(args.core.read_bytes())['episodes'] if r['arm']=='era_ep100']
    manifest = json.loads(args.manifest.read_bytes())
    if sha(args.references) != manifest['references_sha256']:
        raise ValueError('pair reference file differs from manifest')
    refs = {(ref['difficulty'],ref['scenario']):ref['shared']
            for ref in json.loads(args.references.read_bytes())['cases']}
    result = report(load_external(args.root,manifest,refs),core,manifest['analysis'])
    with args.output.open('xb') as file:
        file.write(canonical(dict(arm=manifest['arm'],manifest_sha256=sha(args.manifest),by_difficulty=result))+b'\n')
