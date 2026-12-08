"""Verify or execute the pinned ERA schedule, with durable per-arm receipts."""
import argparse
from contextlib import contextmanager
import json
import os
import signal
from pathlib import Path
import sys
import time
import traceback
from uuid import uuid4

from metrics import ARMS, LEVELS, aggregate, score
from plan import ARCHIVE, HERE, PROPOSAL, digest, encoded, file_sha, verify


@contextmanager
def run_lock(path):
    if path.resolve() != path:
        raise ValueError('aliased run lock')
    with path.open('a+b') as lock:
        if os.name == 'nt':
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield lock.fileno()


def read(path):
    if path.resolve(strict=True) != path or not path.is_file():
        raise ValueError(f'aliased or invalid file: {path}')
    return json.loads(path.read_bytes())


def publish(path, value):
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    temp = path.with_name(f'.{path.name}.{uuid4().hex}.tmp')
    with temp.open('xb') as handle:
        handle.write(encoded(value) + b'\n')
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def directory(path):
    path.mkdir(mode=0o700, exist_ok=True)
    if path.resolve(strict=True) != path:
        raise ValueError(f'aliased directory: {path}')
    return path


def validate_attempt(attempt, case, arm, horizon, reference, assets):
    from bridge import pair_gate
    from smoke import read_pre_action

    actual = read_pre_action(attempt)
    if reference is not None:
        pair_gate(reference, actual, lambda: None)
    path = attempt.path
    if (path / 'worker_failure.json').exists() or (path / 'failure.json').exists():
        raise ValueError(f'failed worker output: {path}')
    episode = read(path / 'episode.json')
    identity = (episode['difficulty'], episode['scenario'], episode['arm'])
    if identity != (case['difficulty'], case['scenario'], arm):
        raise ValueError('episode identity mismatch')
    frames = episode['frames']
    termination = episode['termination']
    if (episode['requested_horizon'] != horizon or not 1 <= frames <= horizon or
            termination not in ('horizon', 'goal_reached') or (termination == 'horizon' and frames != horizon)):
        raise ValueError('invalid completed episode')
    frozen = episode['frozen_state_sha256']
    if not frozen['before'] or frozen['before'] != frozen['after']:
        raise ValueError('frozen state changed')
    if assets is not None:
        names = ['bc_il'] if arm == 'bc_il' else ['full_era_ep100', 'full_era_bank']
        if episode['artifact_sha256'] != {name: assets[name]['sha256'] for name in names}:
            raise ValueError('frozen artifact mismatch')
    verified = episode['saved_trace_verification']
    decisions, warnings, collisions = (episode[key] for key in ('decision_count', 'warning_count', 'collision_count'))
    if (verified['frames'], verified['decisions'], verified['warnings'], verified['collisions']) != (frames, decisions, warnings, collisions):
        raise ValueError('episode counters differ from saved-trace verification')
    trace = path / 'trace.jsonl'
    if (trace.resolve(strict=True) != trace or file_sha(trace) != verified['trace_sha256']
            or trace.stat().st_size != episode['trace_bytes']):
        raise ValueError('verified trace changed')
    return episode, actual


def execute(root, run_id, manifest, manifest_sha, resume, launch, *, prepare=None, fixture=False):
    from bridge import Attempt, component
    from smoke import _draw_coverage

    if not root.is_absolute() or root.resolve(strict=True) != root or not root.is_dir():
        raise ValueError('run root must be an existing absolute directory without aliases')
    target = root / component(run_id)
    run = Attempt(target) if resume else Attempt.create(root, run_id)
    if target.resolve(strict=True) != target or not target.is_dir():
        raise ValueError('invalid run directory')
    with run_lock(target / '.lock') as lock_fd:
        identity = dict(fixture=fixture, manifest_sha256=manifest_sha, schedule_sha256=manifest['schedule_sha256'])
        run_state = dict(**identity, schedule=manifest['schedule'])
        identity_path = target / 'run.json'
        if resume:
            if read(identity_path) != run_state:
                raise ValueError('resume manifest or execution mode differs')
            if (target / 'scores.json').exists():
                raise ValueError('run already has a published score report')
        else:
            publish(identity_path, run_state)
        source = prepare(run) if prepare else None
        rows, cases = [], []
        for case in manifest['schedule']:
            case_path = directory(directory(target / case['difficulty']) / str(case['scenario']))
            reference = None
            attempts, episodes = [], []
            for arm in case['arms']:
                arm_path = directory(case_path / component(arm))
                receipt = arm_path / 'complete.json'
                if receipt.exists() or receipt.is_symlink():
                    saved = read(receipt)
                    attempt = Attempt(arm_path / component(saved['attempt']))
                    episode, actual = validate_attempt(attempt, case, arm, manifest['horizon'], reference,
                                                       manifest.get('frozen_assets'))
                    if any(file_sha(attempt.path / name) != saved[key] for name, key in
                           (('episode.json', 'episode_sha256'), ('pre_action.json', 'pre_action_sha256'))):
                        raise ValueError('completed output changed')
                    elapsed = saved['worker_wall_seconds']
                else:
                    attempt = Attempt.create(arm_path, 'attempt-' + uuid4().hex)
                    started = time.monotonic()
                    try:
                        launch(attempt, arm, case, manifest['horizon'], reference, source, lock_fd)
                        elapsed = time.monotonic() - started
                        episode, actual = validate_attempt(attempt, case, arm, manifest['horizon'], reference,
                                                           manifest.get('frozen_assets'))
                    except BaseException as exc:
                        attempt.write('failure.json', dict(error=str(exc), type=type(exc).__name__,
                                                           traceback=traceback.format_exc()))
                        raise
                    publish(receipt, dict(attempt=attempt.path.name, worker_wall_seconds=elapsed,
                                          episode_sha256=file_sha(attempt.path / 'episode.json'),
                                          pre_action_sha256=file_sha(attempt.path / 'pre_action.json')))
                if reference is None:
                    reference = actual
                attempts.append(attempt)
                episodes.append(episode)
                rows.append(dict(difficulty=case['difficulty'], scenario=case['scenario'], arm=arm,
                                 termination=episode['termination'], frames=episode['frames'],
                                 decisions=episode['decision_count'], warnings=episode['warning_count'],
                                 collisions=episode['collision_count'], worker_wall_seconds=elapsed,
                                 attempt=attempt.path.relative_to(target).as_posix()))
            cases.append(dict(difficulty=case['difficulty'], scenario=case['scenario'], digests=reference,
                              draw_coverage=_draw_coverage(attempts, episodes)))
        expected = {level: [case['scenario'] for case in manifest['schedule'] if case['difficulty'] == level]
                    for level in LEVELS}
        for row in rows:
            row['score'] = score(row['decisions'], row['warnings'], row['collisions'])
        publish(target / 'scores.json', dict(**identity, episodes=rows, cases=cases,
                                             primary=aggregate(rows, expected, manifest.get('analysis'))))
    return target / 'scores.json'


def check_approval(approval, manifest_sha, run_id, runtime_sha):
    if (approval.get('schema') != 'era-scored-author-approval-v1'
            or approval.get('manifest_sha256') != manifest_sha
            or approval.get('run_id') != run_id
            or approval.get('isaac_python_sha256') != runtime_sha
            or approval.get('allow_scored_execution') is not True
            or any(not isinstance(approval.get(key), str) or not approval[key].strip()
                   for key in ('author', 'authorization_reference', 'seed_audit_disposition',
                               'analysis_disposition', 'resource_cap_and_failure_policy', 'runtime_verification'))):
        raise ValueError('separate author approval tied to this manifest, run and runtime is required')


def live_worker(args, manifest, manifest_sha):
    import harness
    from bridge import Attempt
    from smoke import SOURCE_MEMBERS, remote_launcher, stage_sources

    if sys.platform != 'linux':
        raise ValueError('scored execution requires the Linux Isaac standalone runtime')
    isaac = args.isaac_python.resolve(strict=True)
    if isaac.name != 'python.sh' or not os.access(isaac, os.X_OK):
        raise ValueError('expected bundled executable python.sh')
    check_approval(read(args.approval.resolve(strict=True)), manifest_sha, args.run_id, file_sha(isaac))
    root = args.run_root
    for path in (isaac.parent, args.archive.resolve().parent, HERE.parent.parent):
        if root == path or path in root.parents:
            raise ValueError(f'output root is inside protected inputs: {path}')
    harness.ARCHIVE = args.archive.resolve(strict=True)
    def prepare(run):
        source = run.path / 'archived_src'
        staging = source
        if not source.exists():
            scratch = Attempt.create(run.path, 'source-stage-' + uuid4().hex)
            staging, _ = stage_sources(scratch)
        for name in SOURCE_MEMBERS:
            target = staging / name
            if target.resolve(strict=True) != target or file_sha(target) != manifest['source_sha256'][name]:
                raise ValueError(f'staged source differs from pin: {name}')
        if staging != source:
            staging.rename(source)
        return source
    launcher = remote_launcher(isaac, worker=HERE / 'worker.py', extra_env={
        'ERA_SCORED_MANIFEST': str(args.manifest.resolve(strict=True)), 'ERA_SCORED_MANIFEST_SHA256': manifest_sha})
    def launch(attempt, arm, case, horizon, reference, source, lock_fd):
        launcher(attempt, arm, case['scenario'], horizon, manifest['timeout_per_arm'], reference, source,
                 pass_fds=(lock_fd,))
    return launch, prepare


def progress(root, run_id):
    from bridge import component

    run = root / component(run_id)
    if not root.is_absolute() or run.resolve(strict=True) != run:
        raise ValueError('run path must be absolute and cannot use aliases')
    state = read(run / 'run.json')
    schedule = state['schedule']
    if digest(schedule) != state['schedule_sha256']:
        raise ValueError('stored run schedule digest mismatch')
    missing_pairs = {level: [] for level in LEVELS}
    incomplete = []
    planned = completed = 0
    for case in schedule:
        level, scenario = case['difficulty'], case['scenario']
        case_path = run / level / str(scenario)
        planned += len(case['arms'])
        missing = [arm for arm in case['arms'] if not (case_path / arm / 'complete.json').is_file()]
        completed += len(case['arms']) - len(missing)
        if missing:
            incomplete.append(dict(difficulty=level, scenario=scenario, missing_arms=missing))
        if set(missing).intersection(ARMS[:2]):
            missing_pairs[level].append(scenario)
    return dict(planned=planned, completed=completed, incomplete_scenarios=incomplete,
                missing_primary_pairs=missing_pairs, report_published=(run / 'scores.json').is_file())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    for name in ('dry-run', 'run'):
        mode = modes.add_parser(name)
        mode.add_argument('--manifest', type=Path, required=True)
        mode.add_argument('--proposal', type=Path, default=PROPOSAL)
        mode.add_argument('--archive', type=Path, default=ARCHIVE)
    run = modes.choices['run']
    run.add_argument('--isaac-python', type=Path, required=True)
    run.add_argument('--approval', type=Path, required=True)
    fixture = modes.add_parser('fixture')
    fixture.add_argument('--fault', choices=('mismatch', 'interrupt'))
    status = modes.add_parser('status')
    status.add_argument('--run-id', required=True)
    status.add_argument('--run-root', type=Path, required=True)
    for mode in (run, fixture):
        mode.add_argument('--run-id', required=True)
        mode.add_argument('--run-root', type=Path, required=True)
        mode.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.mode == 'status':
        print(json.dumps(progress(args.run_root, args.run_id), indent=2))
        return
    if args.mode == 'fixture':
        from cpu_fixture import fixture_launch
        schedule = [dict(difficulty='medium', scenario=1, arms=list(ARMS))]
        manifest = dict(horizon=1, schedule=schedule, schedule_sha256=digest(schedule))
        result = execute(args.run_root, args.run_id, manifest, digest(manifest), args.resume,
                         fixture_launch(args.fault), fixture=True)
    else:
        manifest_sha = file_sha(args.manifest)
        manifest = verify(args.manifest, args.proposal, args.archive)
        if args.mode == 'dry-run':
            counts = {level: sum(c['difficulty'] == level for c in manifest['schedule']) for level in LEVELS}
            print(json.dumps(dict(scenarios=counts, total=sum(counts.values()), episodes=sum(len(c['arms']) for c in manifest['schedule']),
                                  manifest_sha256=manifest_sha, pending=manifest['pending']), indent=2))
            return
        def terminate(*_):
            raise KeyboardInterrupt('scored supervisor terminated')
        signal.signal(signal.SIGTERM, terminate)
        launch, prepare = live_worker(args, manifest, manifest_sha)
        result = execute(args.run_root, args.run_id, manifest, manifest_sha, args.resume, launch, prepare=prepare)
    print(result)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
