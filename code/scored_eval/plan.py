"""Build and verify the candidate schedule and its input pins on CPU."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

from metrics import ARMS, LEVELS

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
REVISION = CODE.parent
PROPOSAL = REVISION / 'issues/HELD_OUT_RUN_MANIFEST.proposed.json'
ARCHIVE = REVISION / 'evidence_archive/2026-11-24-local-v1/era-baseline.zip'
ARCHIVE_SHA = '92ecdfc4c6155ddf6defa5ef801ef273b800347fa5a24d754167389813641b10'
SMOKE_IDS = {'medium': [7241000], 'extreme': [9241000]}
FILES = ('scored_eval/runner.py', 'scored_eval/metrics.py', 'scored_eval/plan.py', 'scored_eval/worker.py',
         'scored_eval/launch.sh',
         'sim_bridge/bridge.py', 'sim_bridge/episode.py', 'sim_bridge/smoke.py', 'sim_bridge/isaac_worker.py',
         'heldout_eval/controllers.py', 'heldout_eval/harness.py', 'heldout_eval/_archived.py')
sys.path[:0] = [str(CODE / 'sim_bridge'), str(CODE / 'heldout_eval')]


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def file_sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def schedule_for(seeds):
    if set(seeds) != set(LEVELS):
        raise ValueError('expected medium and extreme seed lists')
    used = set()
    held_out = set()
    schedule = []
    for level in LEVELS:
        partitions = seeds[level]
        if set(partitions) != {'smoke', 'development', 'held_out'} or partitions['smoke'] != SMOKE_IDS[level]:
            raise ValueError('unexpected scenario partitions')
        ids = partitions['held_out']
        if len(ids) != 80:
            raise ValueError(f'{level}: expected exactly 80 held-out IDs')
        for name, values in partitions.items():
            if (any(type(n) is not int or n <= 0 or n >= 2**32 for n in values)
                    or len(set(values)) != len(values) or used.intersection(values)):
                raise ValueError(f'{level}/{name}: duplicate, overlap or invalid scenario ID')
            used.update(values)
        held_out.update(ids)
        for index, scenario in enumerate(ids):
            offset = index % len(ARMS)
            schedule.append(dict(difficulty=level, scenario=scenario, arms=list(ARMS[offset:] + ARMS[:offset])))
    return schedule, held_out


def build(proposal, archive):
    import harness
    from smoke import SOURCE_MEMBERS

    spec = json.loads(proposal.read_bytes())
    if tuple(spec['arms']['core']) != ARMS or spec['limits']['horizon_steps'] != 2000:
        raise ValueError('unexpected core arms or horizon')
    schedule, held_out = schedule_for(spec['candidate_seeds'])
    if file_sha(archive) != ARCHIVE_SHA:
        raise ValueError('archive hash mismatch')
    old_evaluations = set()
    scanned = []
    with zipfile.ZipFile(archive) as z:
        for member in z.namelist():
            if not member.startswith('project/outputs/metrics_regen/') or not member.endswith('.csv'):
                continue
            with z.open(member) as binary, io.TextIOWrapper(binary, encoding='utf-8-sig', newline='') as text:
                rows = csv.DictReader(text)
                if not rows.fieldnames or 'episode_seed' not in rows.fieldnames:
                    continue
                scanned.append(member)
                old_evaluations.update(int(row['episode_seed']) for row in rows if row['episode_seed'])
        if held_out & old_evaluations:
            raise ValueError(f'historical evaluation overlap: {sorted(held_out & old_evaluations)}')
        assets = spec['frozen_assets']
        if set(assets) != set(harness.ASSETS):
            raise ValueError('unexpected frozen assets')
        for key, (relative, sha) in harness.ASSETS.items():
            pin = assets[key]
            if pin != {'member': 'project/' + relative, 'sha256': sha} or hashlib.sha256(z.read(pin['member'])).hexdigest() != sha:
                raise ValueError(f'frozen artifact mismatch: {key}')
        sources = {name: hashlib.sha256(z.read('project/src/' + name)).hexdigest() for name in SOURCE_MEMBERS}
    analysis = dict(spec['analysis'], estimator='paired mean, equal episode weights within difficulty',
                    bootstrap_rng='NumPy PCG64', percentile_method='linear',
                    per_arm_sd='sample SD across scenarios (ddof=1)',
                    primary_test='two-sided paired sign flip on ERA minus BC-IL within each difficulty',
                    sign_flip_null='independent scenario differences with exchangeable signs under the null',
                    sign_flip_exact='enumerate up to 16 nonzero pairs, count ties as extreme',
                    sign_flip_draws=99999, sign_flip_seeds={'medium': 24786, 'extreme': 24787},
                    sign_flip_mc='PCG64 with replacement, (exceedances + 1)/(draws + 1)',
                    multiplicity='Holm across the two primary tests, family alpha 0.05',
                    margin_use='descriptive context only, no equivalence or safety decision',
                    fidelity_threshold_use='secondary command-sensitivity diagnostic only')
    pins = {name: file_sha(CODE / name) for name in FILES}
    return dict(schema='era-scored-candidate-v1', launch_status='pending explicit approval',
                proposal_sha256=file_sha(proposal), archive_sha256=ARCHIVE_SHA,
                source_sha256=sources, code_sha256=pins, frozen_assets=assets,
                metric=dict(formula='(decisions - warnings - collisions) / max(1, decisions)',
                            goal_order='count pre-action decision, then skip terminal incidents',
                            source_sha256=pins['scored_eval/metrics.py']),
                seed_partitions=spec['candidate_seeds'], schedule=schedule, schedule_sha256=digest(schedule),
                ordering='rotate core order by scenario index within each difficulty',
                horizon=2000, timeout_per_arm=600, analysis=analysis, analysis_sha256=digest(analysis),
                historical_audit=dict(scanned_members=sorted(scanned), observed_episode_seeds=sorted(old_evaluations),
                                      overlap=[], complete_training_seed_inventory=False),
                pending=['final seed sign-off and historical/training-overlap disposition',
                         'author sign-off on pinned analysis',
                         'resource cap and failure policy', 'live runtime and scored launch authorization'])


def verify(manifest_path, proposal, archive):
    received = json.loads(manifest_path.read_bytes())
    expected = build(proposal, archive)
    if received != expected:
        raise ValueError('candidate manifest differs from verified inputs and schedule')
    return received


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plan = build(PROPOSAL, ARCHIVE)
    with args.output.open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(plan, handle, indent=2, sort_keys=True)
        handle.write('\n')


if __name__ == '__main__':
    main()
