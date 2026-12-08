"""Sequential smoke supervisor. No scoring. Invoke with the verified Isaac python.sh."""
import argparse
from contextlib import ExitStack
import hashlib
from itertools import zip_longest
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'heldout_eval'))
import harness
from bridge import Attempt, compare_draws, pair_evidence, pair_gate, smoke_difficulty


SOURCE_MEMBERS = (
    '__init__.py', 'scripts/_bootstrap.py', 'sim_shared/__init__.py', 'sim_shared/constants.py',
    'sim_shared/difficulty.py', 'sim_shared/environment.py', 'sim_shared/challenger/__init__.py',
    'sim_shared/challenger/situation.py', 'sim_shared/challenger/velocity.py',
    'sim_shared/intruders/__init__.py', 'sim_shared/intruders/base.py', 'sim_shared/intruders/bird.py',
    'sim_shared/intruders/drone.py', 'sim_shared/intruders/policy.py', 'sim_shared/intruders/static.py',
)


def stage_sources(attempt):
    root = Attempt.create(attempt.path, 'archived_src').path
    pins = {}
    with harness.FrozenArchive() as archive:
        for name in SOURCE_MEMBERS:
            data = archive.member('project/src/' + name)
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.resolve() != target:
                raise ValueError('aliased staged source path')
            with target.open('xb') as writer:
                writer.write(data)
            pins[name] = hashlib.sha256(data).hexdigest()
    return root, pins


def _bundle_pins():
    files = [('sim_bridge', n) for n in ('bridge.py','episode.py','smoke.py','isaac_worker.py')]
    files += [('heldout_eval', n) for n in ('harness.py','controllers.py','_archived.py')]
    return {f'{d}/{n}': hashlib.sha256((HERE.parent / d / n).read_bytes()).hexdigest() for d, n in files}


def _verify_file(path):
    if path.resolve(strict=True) != path or not path.is_file():
        raise ValueError(f'missing or aliased declared input: {path}')
    return path


def _read(attempt, name):
    return json.loads(_verify_file(attempt.path / name).read_bytes())


def read_pre_action(attempt):
    payload = _read(attempt, 'pre_action.json')
    actual = pair_evidence(payload['reset'], payload['first_action'], payload['exogenous'])
    if actual != payload['digests']:
        raise ValueError('pre-action snapshot digest differs from declared evidence')
    return actual


def _draw_coverage(attempts, episodes):
    coverage = dict(first_shared_any=0, later_shared_any=0, first_shared_all=0,
                    later_shared_all=0, observed_per_arm=[0] * len(attempts))
    hashes = [hashlib.sha256() for _ in attempts]
    counts = [0] * len(attempts)
    with ExitStack() as stack:
        inputs = [stack.enter_context(_verify_file(a.path / 'trace.jsonl').open('rb')) for a in attempts]
        for index, lines in enumerate(zip_longest(*inputs)):
            ledgers = []
            for arm_index, line in enumerate(lines):
                if line is None:
                    ledgers.append([])
                    continue
                hashes[arm_index].update(line)
                counts[arm_index] += 1
                frame = json.loads(line)
                rows = frame['spawn_draws']
                if frame['step'] != index or any(row['key'][0] != index for row in rows):
                    raise ValueError('trace or spawn ledger out of step order')
                ledgers.append(rows)
                coverage['observed_per_arm'][arm_index] += len(rows)
            scope = 'first' if index == 0 else 'later'
            coverage[f'{scope}_shared_any'] += compare_draws(ledgers)
            distinct = [{tuple(row['key']) for row in rows} for rows in ledgers]
            coverage[f'{scope}_shared_all'] += len(set.intersection(*distinct))
    for attempt, episode, h, n in zip(attempts, episodes, hashes, counts):
        if (n != episode['frames'] or h.hexdigest() != episode['saved_trace_verification']['trace_sha256']
                or (attempt.path / 'trace.jsonl').stat().st_size != episode['trace_bytes']):
            raise ValueError('declared episode trace differs from verified output')
    return coverage

def run_smoke(root, run_id, scenarios, steps, timeout, *, parent_id=None, launch=None):
    scenarios = list(scenarios)
    if not scenarios or len(set(scenarios)) != len(scenarios):
        raise ValueError('specify one or both distinct smoke scenarios')
    for scenario in scenarios:
        smoke_difficulty(scenario)
    if not 1 <= steps <= 2000 or not 1 <= timeout <= 1800:
        raise ValueError('limits: 1–2000 physics steps and 1–1800 second timeout per arm')
    if parent_id is not None:
        from bridge import component
        parent = Path(root) / component(parent_id)
        if parent.resolve() != parent or not (parent / 'manifest.json').is_file():
            raise ValueError('retry parent is not an existing, unaliased declared attempt')
    if launch is None:
        raise ValueError('explicit smoke worker launcher required')
    run = Attempt.create(root, run_id)
    run.write('manifest.json', dict(unscored=True, run_id=run_id, parent_id=parent_id,
                                   scenarios=scenarios, steps=steps, timeout_per_arm_s=timeout,
                                   ordered_arms=harness.ARMS, archive_sha256=harness.ARCHIVE_SHA,
                                   bundle_sha256=_bundle_pins()))
    started = time.perf_counter()
    current = None
    try:
        source, pins = stage_sources(run)
        run.write('source_sha256.json', pins)
        summaries = []
        for scenario in scenarios:
            cases = Attempt.create(run.path, str(scenario))
            arms, records = [], []
            reference = None
            for arm in harness.ARMS:
                attempt = Attempt.create(cases.path, arm)
                current = (scenario, arm)
                launched = time.perf_counter()
                launch(attempt, arm, scenario, steps, timeout, reference, source)
                elapsed = time.perf_counter() - launched
                p = read_pre_action(attempt)
                if reference is None:
                    reference = p
                pair_gate(reference, p, lambda: None)
                result = _read(attempt, 'episode.json')
                if (result['arm'], result['scenario']) != (arm, scenario):
                    raise ValueError('worker exported the wrong arm or scenario')
                result['timing']['process_wall_seconds'] = elapsed
                records.append(result)
                arms.append(attempt)
            summaries.append(dict(scenario=scenario, difficulty=smoke_difficulty(scenario),
                                  digests=reference, draw_coverage=_draw_coverage(arms, records), arms=records,
                                  nonempty_inference_verified_all_arms=all(
                                      row['saved_trace_verification']['nonempty_observation_inference_verified']
                                      for row in records)))
        run.write('summary.json', dict(unscored=True, elapsed_seconds=time.perf_counter() - started,
                                      cases=summaries))
        return run.path
    except BaseException as exc:
        run.write('failure.json', dict(current=current, error=f'{type(exc).__name__}: {exc}', unscored=True))
        raise


def _child_env(attempt):
    variables = {'XDG_CACHE_HOME': 'cache', 'XDG_CONFIG_HOME': 'config',
                 'XDG_DATA_HOME': 'data', 'XDG_STATE_HOME': 'state', 'TMPDIR': 'tmp',
                 'TORCH_HOME': 'torch', 'CUDA_CACHE_PATH': 'cuda_cache',
                 'HF_HOME': 'hf', 'MPLCONFIGDIR': 'matplotlib', 'XDG_RUNTIME_DIR': 'runtime'}
    env = dict(os.environ)
    for variable, directory in variables.items():
        env[variable] = str(Attempt.create(attempt.path, directory).path)
    env['TMP'] = env['TEMP'] = env['TMPDIR']
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    env['PYTHONNOUSERSITE'] = '1'
    env['OMP_NUM_THREADS'] = '1'
    env.pop('PYTHONPATH', None)
    return env


def _stop_group(proc):
    # Linux standalone target. Bound the cooldown and also kill stragglers in the group.
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            break
        if sig == signal.SIGTERM:
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                pass
    proc.wait(timeout=8)


def _require_worker_success(attempt, returncode):
    failure_path = attempt.path / 'worker_failure.json'
    if failure_path.exists():
        failure = _read(attempt, 'worker_failure.json')
        raise RuntimeError(f"{failure['phase']}: {failure['type']}: {failure['message']} "
                           f'(worker exit {returncode}; see {failure_path})')
    if returncode:
        raise RuntimeError(f'worker exited {returncode}; see {attempt.path / "console.log"}')


def remote_launcher(isaac_python, *, worker=HERE / 'isaac_worker.py', extra_env=None):
    def launch(attempt, arm, scenario, steps, timeout, reference, source, *, pass_fds=()):
        from bridge import canonical
        args = [str(isaac_python), '-B', str(worker), '--attempt', str(attempt.path),
                '--source', str(source), '--archive', str(harness.ARCHIVE), '--arm', arm,
                '--scenario', str(scenario), '--steps', str(steps),
                '--reference', canonical(reference).decode('ascii')]
        attempt.write('launch.json', {'argv': args})
        env = _child_env(attempt)
        env.update(extra_env or {})
        with attempt.open('console.log') as log:
            with subprocess.Popen(args, cwd=attempt.path, env=env, stdout=log, stderr=subprocess.STDOUT,
                                  start_new_session=True, pass_fds=pass_fds) as proc:
                try:
                    _require_worker_success(attempt, proc.wait(timeout=timeout))
                finally:
                    _stop_group(proc)
    return launch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--isaac-python', type=Path, required=True)
    p.add_argument('--archive', type=Path, required=True)
    p.add_argument('--run-root', type=Path, required=True)
    p.add_argument('--run-id', required=True)
    p.add_argument('--retry-of')
    p.add_argument('--scenario', type=int, action='append', required=True)
    p.add_argument('--steps', type=int, default=32)
    p.add_argument('--timeout-per-arm', type=int, default=180)
    args = p.parse_args()
    if sys.platform != 'linux':
        p.error('live smoke requires the Linux Isaac standalone runtime')
    for scenario in args.scenario:
        smoke_difficulty(scenario)
    harness.ARCHIVE = args.archive.resolve(strict=True)
    isaac = args.isaac_python.resolve(strict=True)
    run_root = args.run_root
    if not run_root.is_absolute() or run_root.resolve(strict=True) != run_root:
        p.error('run root must be a distinct existing absolute directory without aliases')
    for own in (harness.ARCHIVE.parent, isaac.parent, HERE.parent):
        if run_root == own or own in run_root.parents:
            p.error('run root cannot equal or be inside the input archive, install, or code tree')
    completed = run_smoke(run_root, args.run_id, args.scenario, args.steps,
                          args.timeout_per_arm, parent_id=args.retry_of, launch=remote_launcher(isaac))
    print(completed / 'summary.json', flush=True)


if __name__ == '__main__':
    main()
