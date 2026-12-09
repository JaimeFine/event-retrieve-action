"""Pinned, sequential clustering campaign. No simulator imports in the parent."""
import argparse
from contextlib import contextmanager
import gzip
import hashlib
from itertools import zip_longest
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback
from uuid import uuid4

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROPOSAL = ROOT/'issues/training_repeat_pilot/CLUSTERING_MANIFEST.proposed.json'
ARMS = ('era_ep100', 'era_ep100_all_survivors')
STARTS = {'medium': 7243000, 'extreme': 9243000}
RUNTIME_FILES = ('isaac-sim-5.1.0/VERSION', 'isaac-sim-5.1.0/python.sh', 'deps/nvidia-egl-icd.json')
SCORED_FILES = ('scored.py', 'scored_worker.py', 'launch_scored.sh', 'test_scored.py')
RUN_ID = 'era-cluster-scored-v1'
DISK_FLOOR = 1 << 30
DISK_PER_WORKER = 36_000_000  # conservative projection from old extreme trace, extrapolated to cap plus logs
TIMEOUT = 600  # inherited full-horizon Isaac pilot allowance, not the short development timeout
sys.path[:0] = [str(HERE.parent/'sim_bridge'), str(HERE.parent/'heldout_eval')]
import harness
from bridge import Attempt, canonical, compare_draws, pair_gate
from smoke import SOURCE_MEMBERS, read_pre_action, remote_launcher, stage_sources


def read(path):
    if not path.is_file() or path.resolve() != path.absolute():
        raise ValueError(f'invalid or aliased file: {path}')
    return json.loads(path.read_bytes())


def syncdir(path):
    if os.name != 'nt':
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def publish(path, value):
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    temp = path.with_name(f'.{path.name}.{uuid4().hex}.tmp')
    with temp.open('xb') as f:
        f.write(canonical(value) + b'\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)
    syncdir(path.parent)


def sha_stream(stream):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(1 << 20), b''):
        h.update(block)
    return h.hexdigest()


def sha(path):
    with path.open('rb') as f:
        return sha_stream(f)


def scenario_config(scenario):
    for level, start in STARTS.items():
        if start <= scenario < start + 80:
            return level, list(ARMS if (scenario - start) % 2 == 0 else reversed(ARMS))
    raise ValueError(f'unapproved scored scenario {scenario}')


def check_schedule(schedule):
    expected = [dict(difficulty=level, scenario=scenario, arm_order=scenario_config(scenario)[1])
                for level, start in STARTS.items() for scenario in range(start, start+80)]
    if schedule != expected:
        raise ValueError('schedule, unique IDs, or prescribed arm order differ')
    return {level: 80 for level in STARTS}


def dense(d, w, c):
    if any(type(n) is not int or n < 0 for n in (d, w, c)):
        raise ValueError('invalid counters')
    return (d-w-c) / max(1, d)


def runtime(setup):
    import numpy as np
    try:
        from importlib.metadata import version
        torch_version = version('torch')
    except Exception:
        torch_version = None
    gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name,driver_version,uuid',
                                   '--format=csv,noheader'], text=True).strip().splitlines()
    if len(gpu) != 1 or not gpu[0].startswith('NVIDIA GeForce RTX 4090,'):
        raise ValueError(f'expected one RTX 4090, got {gpu}')
    return dict(setup=str(setup), gpu=gpu[0], isaac_version=(setup/RUNTIME_FILES[0]).read_text().strip(),
        files={path: sha(setup/path) for path in RUNTIME_FILES}, numpy=np.__version__, torch=torch_version,
        python=sys.version.split()[0], headless=True, omp_threads=1, isolated_worker_cache=True,
        ld_library_path=os.environ.get('LD_LIBRARY_PATH'), vk_icd=os.environ.get('VK_ICD_FILENAMES'),
        vk_driver_files=os.environ.get('VK_DRIVER_FILES'))


def archive_pins(archive):
    harness.ARCHIVE = archive
    with harness.FrozenArchive() as frozen:
        artifacts = {name: hashlib.sha256(frozen.asset(name)).hexdigest()
                     for name in ('full_era_ep100', 'full_era_bank')}
        sources = {name: hashlib.sha256(frozen.member('project/src/'+name)).hexdigest() for name in SOURCE_MEMBERS}
    return artifacts, sources


def build_manifest(archive, runtime_pin, gate):
    proposal = read(PROPOSAL)
    plan = proposal['candidate_evaluation']
    counts = check_schedule(plan['schedule'])
    for path, value in plan['candidate_id_metadata_checks_sha256'].items():
        if sha(ROOT/path) != value:
            raise ValueError(f'proposal ID cross-check pin changed: {path}')
    files = dict(proposal['pins']['local_development_source_sha256'])
    for path, value in files.items():
        if sha(ROOT/path) != value:
            raise ValueError(f'cohort no longer matches passed development: {path}')
    files.update({f'code/clustering_followup/{name}': sha(HERE/name) for name in SCORED_FILES})
    artifacts, sources = archive_pins(archive)
    if (artifacts['full_era_ep100'], artifacts['full_era_bank']) != tuple(
            proposal['pins'][name]['sha256'] for name in ('legacy_frozen_model', 'legacy_frozen_bank')):
        raise ValueError('frozen artifact differs from proposal')
    if sha(gate) != 'fe2d62b554af39939c006b46ad35124640cec3b66f82fcfbfaa11c341ad61e4d':
        raise ValueError('development evidence bundle mismatch')
    import tarfile
    with tarfile.open(gate, 'r:gz') as archive_file:
        prior = [m for m in archive_file.getmembers() if m.isfile() and m.name.endswith('/inputs.json')]
        if len(prior) != 1:
            raise ValueError('missing or duplicate development input receipt')
        prior = json.load(archive_file.extractfile(prior[0]))
        passed = [m for m in archive_file.getmembers() if m.isfile() and m.name.endswith('/summary.json')]
        if len(passed) != 1 or json.load(archive_file.extractfile(passed[0]))['status'] != 'PASS':
            raise ValueError('missing PASS from development gate')
    prior_files = {f'code/{path}': value for path, value in prior['bridge'].items()}
    prior_files.update({f'code/clustering_followup/{path}': value for path, value in prior['followup'].items()})
    if prior['sources'] != sources or prior['archive'] != harness.ARCHIVE_SHA or any(files[path] != value for path, value in prior_files.items()):
        raise ValueError('archived development input pins differ')
    return dict(schema='era-clustering-scored-v1', run_id=RUN_ID, schedule=plan['schedule'], counts=counts,
        steps=plan['max_steps_per_arm'], timeout_seconds=TIMEOUT, minimum_free_bytes=DISK_FLOOR,
        forecast_per_remaining_worker_bytes=DISK_PER_WORKER, proposal_sha256=sha(PROPOSAL),
        prior_development_sha256=sha(gate), analysis=proposal['analysis_proposal'],
        intervention=proposal['intervention'], claim_scope=proposal['claim_scope'], overlap_check=plan['overlap_check'],
        pins=dict(runtime=runtime_pin, artifacts=artifacts, archive_sha256=harness.ARCHIVE_SHA, sources=sources, files=files))


def verify_manifest(path, expected, archive, setup=None):
    manifest = read(path)
    if sha(path) != expected or manifest['schema'] != 'era-clustering-scored-v1' or manifest['run_id'] != RUN_ID:
        raise ValueError('scored manifest identity mismatch')
    if (check_schedule(manifest['schedule']) != manifest['counts'] or manifest['steps'] != 2000 or
            manifest['timeout_seconds'] != TIMEOUT or manifest['minimum_free_bytes'] != DISK_FLOOR):
        raise ValueError('scored plan mismatch')
    pins = manifest['pins']
    for path, value in pins['files'].items():
        if sha(ROOT/path) != value:
            raise ValueError(f'code pin mismatch: {path}')
    if manifest['proposal_sha256'] != sha(PROPOSAL):
        raise ValueError('proposal pin mismatch')
    proposal = read(PROPOSAL)
    if manifest['analysis'] != proposal['analysis_proposal']:
        raise ValueError('analysis configuration differs from proposal')
    if archive_pins(archive) != (pins['artifacts'], pins['sources']) or pins['archive_sha256'] != harness.ARCHIVE_SHA:
        raise ValueError('archive pin mismatch')
    if setup is not None and runtime(setup) != pins['runtime']:
        raise ValueError('remote runtime differs from pinned record')
    return manifest


def pack_trace(attempt, raw_sha, raw_bytes):
    raw = attempt.path/'trace.jsonl'
    packed = attempt.path/'trace.jsonl.gz'
    temp = packed.with_name('.trace.jsonl.gz.tmp')
    if raw.resolve(strict=True) != raw or raw.stat().st_size != raw_bytes or sha(raw) != raw_sha:
        raise ValueError('worker raw trace changed')
    with raw.open('rb') as inp, temp.open('xb') as out:
        with gzip.GzipFile(filename='', mode='wb', fileobj=out, compresslevel=3, mtime=0) as gz:
            shutil.copyfileobj(inp, gz, length=1 << 20)
        out.flush()
        os.fsync(out.fileno())
    with gzip.open(temp, 'rb') as gz:
        if sha_stream(gz) != raw_sha:
            raise ValueError('lossless trace compression mismatch')
    os.replace(temp, packed)
    syncdir(packed.parent)
    return dict(sha256=sha(packed), bytes=packed.stat().st_size)


def read_completion(directory, case, arm, manifest_sha):
    receipt = read(directory/'complete.json')
    identity = (receipt['difficulty'], receipt['scenario'], receipt['arm'], receipt['manifest_sha256'])
    if identity != (case['difficulty'], case['scenario'], arm, manifest_sha):
        raise ValueError('completion receipt identity mismatch')
    name = receipt['attempt']
    if not (name.startswith('attempt-') and len(name) == 40 and all(c in '0123456789abcdef' for c in name[8:])):
        raise ValueError('invalid receipt attempt ID')
    attempt = Attempt(directory/name)
    if read_pre_action(attempt) != receipt['digests'] or read(attempt.path/'episode.json') != receipt['episode']:
        raise ValueError('published attempt evidence changed')
    for rel, expected in receipt['evidence_sha256'].items():
        if sha(attempt.path/rel) != expected:
            raise ValueError(f'changed completed evidence: {attempt.path/rel}')
    gz = attempt.path/'trace.jsonl.gz'
    if not gz.is_file() or gz.resolve() != gz or gz.stat().st_size != receipt['trace_gzip']['bytes'] or sha(gz) != receipt['trace_gzip']['sha256']:
        raise ValueError(f'compressed trace hash or length mismatch: {gz}')
    return receipt, attempt


def pair_record(records):
    if len(records) != 2:
        raise ValueError('exactly two arms required')
    first, second = records
    pair_gate(first[0]['digests'], second[0]['digests'], lambda: None)
    if first[0]['episode']['frozen_state_sha256'] != second[0]['episode']['frozen_state_sha256']:
        raise ValueError('frozen model or bank differs across arms')
    h = [hashlib.sha256(), hashlib.sha256()]
    n = [0, 0]
    seen = [0, 0]
    shared_first = shared_later = 0
    with gzip.open(first[1].path/'trace.jsonl.gz', 'rb') as a, gzip.open(second[1].path/'trace.jsonl.gz', 'rb') as b:
        for i, lines in enumerate(zip_longest(a, b)):
            draws = [[], []]
            for j, line in enumerate(lines):
                if line is None:
                    continue
                h[j].update(line)
                n[j] += 1
                frame = json.loads(line)
                draws[j] = frame['spawn_draws']
                if frame['step'] != i or any(row['key'][0] != i for row in draws[j]):
                    raise ValueError('trace or spawn ledger out of step order')
                seen[j] += len(draws[j])
            common = compare_draws(draws)
            if i == 0:
                shared_first += common
            else:
                shared_later += common
    for j, (receipt, _) in enumerate(records):
        ep = receipt['episode']
        if n[j] != ep['frames'] or h[j].hexdigest() != ep['saved_trace_verification']['trace_sha256']:
            raise ValueError('verified payload hash or frame count differs')
    return dict(difficulty=first[0]['difficulty'], scenario=first[0]['scenario'],
        manifest_sha256=first[0]['manifest_sha256'], digests=first[0]['digests'], order=[r['arm'] for r, _ in records],
        trace_gzip_by_arm={r['arm']: r['trace_gzip'] for r, _ in records},
        first_shared=shared_first, later_shared=shared_later, draws_per_arm=seen)


def certify(attempt, case, arm, manifest, manifest_sha, reference, wall):
    actual = read_pre_action(attempt)
    if reference is not None:
        pair_gate(reference, actual, lambda: None)
    episode = read(attempt.path/'episode.json')
    if (episode['difficulty'], episode['scenario'], episode['arm'], episode['requested_horizon'],
        episode['unscored'], episode['score_manifest_sha256']) != (case['difficulty'], case['scenario'], arm,
        manifest['steps'], False, manifest_sha):
        raise ValueError('episode identity or manifest binding mismatch')
    v = episode['saved_trace_verification']
    f, d, w, c = (episode[k] for k in ('frames', 'decision_count', 'warning_count', 'collision_count'))
    if not 0 < f <= manifest['steps'] or d > f or (f,d,w,c) != tuple(v[k] for k in ('frames','decisions','warnings','collisions')):
        raise ValueError('invalid episode or trace counters')
    dense(d,w,c)
    if (episode['termination'] not in ('goal_reached','horizon') or
        episode['termination']=='horizon' and f != manifest['steps']):
        raise ValueError('invalid termination')
    frozen = episode['frozen_state_sha256']
    if not frozen['before'] or frozen['before'] != frozen['after'] or episode['artifact_sha256'] != manifest['pins']['artifacts']:
        raise ValueError('frozen state/artifacts mismatch')
    if v['nonempty_observation_inference_verified'] != (d > 0):
        raise ValueError('nonempty inference verification inconsistent with decisions')
    if 'schema' in manifest:
        err = v['max_readback_error_per_axis_mps']
        if not math.isfinite(err) or not 0 <= err <= 1e-5 or not v['one_step_per_command']:
            raise ValueError('missing actuator or physics verification')
        if v['same_observation_nonempty'] != d or not 0 <= v['selector_change_gt_0_05'] <= d:
            raise ValueError('invalid selector diagnostic counts')
    if any((attempt.path/file).exists() for file in ('worker_failure.json','failed_frame.json','failure.json')):
        raise ValueError('failed worker output cannot be certified')
    keep = ('episode.json', 'pre_action.json', 'launch.json', 'console.log', 'kit/kit.log')
    return dict(difficulty=case['difficulty'], scenario=case['scenario'], arm=arm, attempt=attempt.path.name,
        manifest_sha256=manifest_sha, digests=actual, episode=episode, worker_wall_seconds=wall,
        evidence_sha256={name: sha(attempt.path/name) for name in keep if (attempt.path/name).is_file()},
        trace_gzip=pack_trace(attempt, v['trace_sha256'], episode['trace_bytes']))


def execute(run, manifest, manifest_sha, resume, launch, *, prepare=None, lock_fds=()):
    if run.resolve() != run:
        raise ValueError('aliased run directory')
    if not resume:
        run.mkdir(mode=0o700)
    elif not run.is_dir():
        raise ValueError('no existing campaign to resume')
    with (run/'.queue.lock').open('a+b') as lock:
        if os.name != 'nt':
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            lock_fds += (lock.fileno(),)
        identity = dict(run_id=run.name, manifest_sha256=manifest_sha, schedule=manifest['schedule'])
        if resume:
            if read(run/'run.json') != identity or (run/'PASS.json').exists():
                raise ValueError('resume differs or campaign is already complete')
        else:
            publish(run/'run.json', identity)
            publish(run/'manifest.json', manifest)
        source = prepare(Attempt(run), resume) if prepare else None
        completed = 0
        total = 2*len(manifest['schedule'])
        for case in manifest['schedule']:
            case_dir = run/str(case['scenario'])
            case_dir.mkdir(exist_ok=True)
            records = []
            for arm in case['arm_order']:
                directory = case_dir/arm
                directory.mkdir(exist_ok=True)
                if (directory/'complete.json').is_file():
                    record = read_completion(directory, case, arm, manifest_sha)
                else:
                    if not records and (case_dir/case['arm_order'][1]/'complete.json').is_file():
                        raise ValueError('second arm receipt exists without first arm receipt')
                    free = shutil.disk_usage(run).free
                    if free < manifest['minimum_free_bytes']:
                        raise RuntimeError(f'disk floor: {free} bytes free before worker, required {manifest["minimum_free_bytes"]}')
                    attempt = Attempt.create(directory, 'attempt-'+uuid4().hex)
                    reference = records[0][0]['digests'] if records else None
                    print(f'start {case["difficulty"]} {case["scenario"]} {arm} {attempt.path}', flush=True)
                    started = time.monotonic()
                    try:
                        launch(attempt, arm, case['scenario'], manifest['steps'], manifest['timeout_seconds'],
                               reference, source, pass_fds=lock_fds)
                        receipt = certify(attempt, case, arm, manifest, manifest_sha, reference, time.monotonic()-started)
                        record = (receipt, attempt)
                        if records:
                            pair_record([*records, record])
                        publish(directory/'complete.json', receipt)
                        # Keep exact raw bytes in the validated gzip; only remove this redundant new copy.
                        (attempt.path/'trace.jsonl').unlink()
                    except BaseException as exc:
                        publish(attempt.path/'failure.json', dict(error=str(exc), kind=type(exc).__name__, traceback=traceback.format_exc()))
                        raise
                    print(f'complete {completed+1}/{total}; worker {receipt["worker_wall_seconds"]:.2f}s; '
                          f'free {shutil.disk_usage(run).free} bytes', flush=True)
                completed += 1
                records.append(record)
            payload = pair_record(records)
            target = case_dir/'pair.json'
            if target.exists():
                if read(target) != payload:
                    raise ValueError('published pair record changed')
            else:
                publish(target, payload)
        return dict(status='PASS', receipts=completed, pairs=len(manifest['schedule']), manifest_sha256=manifest_sha)


def reconcile(run, manifest, manifest_sha):
    import numpy as np
    rng = np.random.Generator(np.random.PCG64(24785))
    output = dict(receipts=0, pairs=0, missing=[], by_difficulty={})
    expected_receipts = set()
    levels = {level: [] for level in STARTS}
    for case in manifest['schedule']:
        directory = run/str(case['scenario'])
        records = []
        for arm in case['arm_order']:
            receipt_path = directory/arm/'complete.json'
            expected_receipts.add(receipt_path)
            if receipt_path.is_file():
                records.append(read_completion(directory/arm, case, arm, manifest_sha))
                output['receipts'] += 1
            else:
                output['missing'].append(dict(difficulty=case['difficulty'], scenario=case['scenario'], arm=arm))
        if len(records) != 2:
            continue
        pair = pair_record(records)
        if read(directory/'pair.json') != pair:
            raise ValueError('published pair differs from evidence')
        output['pairs'] += 1
        levels[case['difficulty']].append({r['arm']: r for r, _ in records})
    if set(run.glob('*/*/complete.json')) - expected_receipts:
        raise ValueError('unexpected completion receipt')
    for level, rows in levels.items():
        if not rows:
            continue
        metrics = {}
        scores = []
        for arm in ARMS:
            data = [row[arm]['episode'] for row in rows]
            values = np.array([dense(ep['decision_count'],ep['warning_count'],ep['collision_count']) for ep in data])
            scores.append(values)
            metrics[arm] = dict(mean=float(values.mean()), sample_sd=float(values.std(ddof=1)) if len(data)>1 else None,
                goals=sum(ep['termination']=='goal_reached' for ep in data), horizons=sum(ep['termination']=='horizon' for ep in data),
                warnings=sum(ep['warning_count'] for ep in data), collisions=sum(ep['collision_count'] for ep in data),
                any_collision_episodes=sum(ep['collision_count']>0 for ep in data),
                decisions=sum(ep['decision_count'] for ep in data),
                selector_changes_gt_0_05=sum(ep['saved_trace_verification'].get('selector_change_gt_0_05',0) for ep in data),
                selector_nonempty=sum(ep['saved_trace_verification'].get('same_observation_nonempty',0) for ep in data),
                max_readback_error_per_axis_mps=max(ep['saved_trace_verification'].get('max_readback_error_per_axis_mps',0.) for ep in data),
                worker_wall_seconds=sum(row[arm]['worker_wall_seconds'] for row in rows),
                trace_raw_bytes=sum(ep['trace_bytes'] for ep in data),
                trace_gzip_bytes=sum(row[arm]['trace_gzip']['bytes'] for row in rows))
        diff = scores[0]-scores[1]
        draws = rng.integers(len(diff), size=(10000,len(diff)))
        interval = np.percentile(diff[draws].mean(axis=1),[2.5,97.5],method='linear')
        output['by_difficulty'][level] = dict(pairs=len(rows), per_arm=metrics, paired_mean_difference=float(diff.mean()),
            paired_sample_sd=float(diff.std(ddof=1)) if len(diff)>1 else None,
            percentile_95=interval.tolist(), descriptive_margin=0.10)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('runtime','freeze','dry-run','run','progress','reconcile'))
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--sha')
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--setup', type=Path)
    parser.add_argument('--run', type=Path)
    parser.add_argument('--runtime-json', type=Path)
    parser.add_argument('--development-evidence', type=Path)
    parser.add_argument('--resume', action='store_true')
    a = parser.parse_args()
    if a.mode == 'runtime':
        print(json.dumps(runtime(a.setup),sort_keys=True))
    elif a.mode == 'freeze':
        manifest = build_manifest(a.archive, read(a.runtime_json), a.development_evidence)
        publish(a.manifest, manifest)
        print(sha(a.manifest))
    elif a.mode == 'progress':
        all_receipts = list(a.run.glob('*/*/complete.json'))
        print(f'{len(all_receipts)}/320 episodes, {len(list(a.run.glob("*/pair.json")))}/160 pairs')
        failed = list(a.run.glob('FAIL-*.json'))
        print('PASS' if (a.run/'PASS.json').is_file() else f'last failure: {max(failed)}' if failed else 'no terminal marker')
    else:
        manifest = verify_manifest(a.manifest, a.sha, a.archive, a.setup)
        if a.mode=='dry-run':
            print(json.dumps(dict(scenarios=manifest['counts'], episodes=320, order_first_each_arm_per_difficulty=40,
                steps=manifest['steps'], timeout=manifest['timeout_seconds'], manifest_sha256=a.sha), sort_keys=True))
        elif a.mode=='reconcile':
            print(json.dumps(reconcile(a.run, manifest, a.sha), sort_keys=True, indent=2, allow_nan=False))
        else:
            if a.setup is None or a.run.name != RUN_ID:
                raise ValueError('the pinned deployment and run ID are required')
            os.fstat(9)  # launch_scored.sh owns the nonblocking shared GPU lock
            if not a.resume and shutil.disk_usage(a.run.parent).free < DISK_FLOOR + 320 * DISK_PER_WORKER:
                raise RuntimeError('insufficient disk for forecast plus one-GiB reserve')
            def prepare(attempt, resume):
                source = attempt.path/'archived_src'
                if resume:
                    pins = {name: sha(source/name) for name in SOURCE_MEMBERS}
                else:
                    source, pins = stage_sources(attempt)
                if pins != manifest['pins']['sources']:
                    raise ValueError('staged environment source hash mismatch')
                return source
            def stop(signum, frame):
                raise KeyboardInterrupt(f'queue interrupted by signal {signum}')
            signal.signal(signal.SIGTERM, stop)
            signal.signal(signal.SIGHUP, stop)
            launch = remote_launcher(a.setup/'isaac-sim-5.1.0/python.sh', worker=HERE/'scored_worker.py',
                                     extra_env={'ERA_CLUSTER_MANIFEST_SHA': a.sha})
            try:
                result = execute(a.run, manifest, a.sha, a.resume, launch, prepare=prepare, lock_fds=(9,))
                publish(a.run/'PASS.json', result)
            except BaseException as exc:
                if (a.run/'run.json').is_file() and (a.resume or not isinstance(exc, FileExistsError)):
                    publish(a.run/f'FAIL-{time.time_ns()}.json', dict(status='FAIL', error=str(exc), traceback=traceback.format_exc()))
                raise


if __name__ == '__main__':
    main()
