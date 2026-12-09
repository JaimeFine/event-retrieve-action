"""Sequential, unscored paired Isaac development supervisor."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent/'sim_bridge'), str(HERE.parent/'heldout_eval')]
import harness
from bridge import Attempt, pair_gate
from smoke import (stage_sources, read_pre_action, remote_launcher, _bundle_pins,
                   _draw_coverage)

SCENARIO = 7241100
STEPS = 32
ARMS = ('era_ep100', 'era_ep100_all_survivors')


def run(root, run_id, launch):
    run_dir = Attempt.create(root, run_id)
    arms, records = [], []
    reference = None
    phase = 'stage pinned environment'
    try:
        source, pins = stage_sources(run_dir)
        own_pins = {name: hashlib.sha256((HERE/name).read_bytes()).hexdigest()
                    for name in ('adapter.py','worker.py','development.py','launch_dev.sh')}
        run_dir.write('inputs.json', dict(archive=harness.ARCHIVE_SHA, sources=pins,
                      bridge=_bundle_pins(), followup=own_pins, arms=ARMS,
                      scenario=SCENARIO, steps=STEPS, unscored=True))
        for arm in ARMS:
            phase = arm
            attempt = Attempt.create(run_dir.path, arm)
            start = time.monotonic()
            launch(attempt, arm, SCENARIO, STEPS, 180, reference, source)
            state = read_pre_action(attempt)
            if reference is None:
                reference = state
            pair_gate(reference, state, lambda: None)
            ep = json.loads((attempt.path/'episode.json').read_bytes())
            if (ep['arm'],ep['scenario'],ep['requested_horizon'],ep['unscored']) != (arm,SCENARIO,STEPS,True):
                raise ValueError('unexpected worker identity or horizon')
            ep['timing']['worker_wall_seconds'] = time.monotonic()-start
            arms.append(attempt)
            records.append(ep)
        phase = 'verify paired evidence'
        if records[0]['frozen_state_sha256'] != records[1]['frozen_state_sha256']:
            raise ValueError('different frozen controller states across arms')
        if records[0]['artifact_sha256'] != records[1]['artifact_sha256']:
            raise ValueError('different frozen artifacts across arms')
        coverage = _draw_coverage(arms, records)
        nonempty = all(ep['saved_trace_verification']['nonempty_observation_inference_verified'] for ep in records)
        path = run_dir.path/'summary.json'
        run_dir.write('summary.json',dict(status='PASS' if nonempty else 'INCOMPLETE_EMPTY',
                      unscored=True, digests=reference, draw_coverage=coverage, arms=records))
        if not nonempty:
            raise ValueError('nonempty inference incomplete; see '+str(path))
        return path
    except BaseException as exc:
        run_dir.write('failure.json',dict(phase=phase,error=str(exc)))
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('isaac-python','archive','run-root'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--run-id',required=True)
    args=p.parse_args()
    harness.ARCHIVE=args.archive.resolve(strict=True)
    isaac=args.isaac_python.resolve(strict=True)
    root=args.run_root.resolve(strict=True)
    for protected in (isaac.parent,harness.ARCHIVE.parent,HERE.parent):
        if root==protected or protected in root.parents:
            p.error('use a distinct run root')
    print(run(root,args.run_id,remote_launcher(isaac,worker=HERE/'worker.py')),flush=True)

if __name__=='__main__':main()
