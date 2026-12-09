"""Run the frozen, unscored native NMPC matrix; preserve exclusive attempts."""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, data):
    temp = path.with_name(f'.{path.name}.{uuid4().hex}')
    with temp.open('x') as stream:
        json.dump(data, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.link(temp, path)
    temp.unlink()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def audit_episode(trace, row):
    totals = Counter()
    statuses = Counter()
    digest = hashlib.sha256()
    maximum = 0.
    goal = False
    with trace.open('rb') as lines:
        for index, line in enumerate(lines):
            digest.update(line)
            frame = json.loads(line)
            a, outcome, solve = (frame[k] for k in ('actuator', 'outcome', 'trace'))
            require(not goal and frame['step'] == index and a['physics_step_after'] == a['physics_step_before'] + 1,
                    'invalid step sequence')
            replay = a['replayed']
            for field in ('requested', 'setter_argument', 'immediate_readback'):
                v = a[field]
                require(len(v) == len(replay) == 3 and all(map(math.isfinite, (*replay, *v))), 'nonfinite actuator')
                maximum = max(maximum, *(abs(x - y) for x, y in zip(replay, v)))
                require(maximum <= 1e-5, 'actuator replay/readback mismatch')
            goal = outcome['goal_reached']
            totals['frames'] += 1
            totals['decision_count'] += bool(frame['object_ids'])
            require(frame['decision_count'] == totals['decision_count'], 'decision count trace mismatch')
            totals['warning_count'] += not goal and outcome['warning']
            totals['collision_count'] += not goal and outcome['collision']
            totals['all_frame_collision_count'] += outcome['collision']
            totals['fallback_steps'] += solve['fallback_reason'] is not None
            totals['deadline_misses'] += solve['deadline_missed']
            if solve['fallback_reason'] is not None:
                require(a['requested'] == [0, 0, 0], 'non-hover fallback')
            statuses[str(solve['native_status'])] += 1
    for field in ('frames', 'decision_count', 'warning_count', 'collision_count', 'all_frame_collision_count',
                  'fallback_steps', 'deadline_misses'):
        require(totals[field] == row[field], f'{field} receipt mismatch')
    d, w, c = (totals[field] for field in ('decision_count', 'warning_count', 'collision_count'))
    require(row['native_status_counts'] == statuses and row['dense_score'] == (d-w-c)/max(1,d), 'status or score mismatch')
    require(row['any_collision'] is bool(totals['all_frame_collision_count']) and
            row['termination'] == ('goal_reached' if goal else 'horizon'), 'termination or collision flag mismatch')
    require(row['trace_sha256'] == digest.hexdigest(), 'trace digest mismatch')
    return dict(max_readback_error_mps=maximum, trace_bytes=trace.stat().st_size)


def run(args):
    import fcntl
    import shutil

    root, bundle, offline = map(Path.resolve, (args.root, args.bundle, args.offline))
    setup = Path('/root/autodl-tmp/era-setup-5.1')
    isaac = setup/'isaac-sim-5.1.0'
    code = bundle/'code/external_nmpc'
    sys.path.insert(0, str(code))
    from matrix import plan, key, select

    archive = bundle/'evidence_archive/2026-11-24-local-v1/era-baseline.zip'
    archive_pin = '92ecdfc4c6155ddf6defa5ef801ef273b800347fa5a24d754167389813641b10'
    require(sha(archive) == archive_pin, 'source archive hash mismatch')
    matrix = plan()
    require(read(code/'DEVELOPMENT_MATRIX.json') == matrix, 'matrix mismatch')
    matrix_pin = sha(code/'DEVELOPMENT_MATRIX.json')
    code_pins = {p.name: sha(p) for p in code.glob('*.py')}
    bridge_pins = {p: sha(bundle/'code'/p) for p in
                   ('sim_bridge/bridge.py', 'sim_bridge/episode.py', 'sim_bridge/smoke.py',
                    'sim_bridge/isaac_worker.py', 'heldout_eval/harness.py', 'heldout_eval/controllers.py',
                    'heldout_eval/_archived.py')}
    root.mkdir(exist_ok=True)
    runtime = subprocess.check_output(['nvidia-smi', '--query-gpu=name,driver_version', '--format=csv,noheader'], text=True).strip()
    launch = dict(runtime=runtime, matrix_sha256=matrix_pin, archive_sha256=archive_pin,
                  code_sha256=code_pins, bridge_sha256=bridge_pins, runner_sha256=sha(Path(__file__)))
    pin_file = root/'queue.json'
    if pin_file.exists():
        require(read(pin_file) == launch, 'refusing resume with changed pins or runtime')
    else:
        write(pin_file, launch)
    if (root/'selection.json').exists():
        raise ValueError('matrix already selected; refusing relaunch')
    env = {k:v for k,v in os.environ.items() if k not in ('PYTHONPATH','PYTHONHOME','PYTHONEXE')}
    env.update(TZ='Asia/Shanghai', PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1',
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    build_env = dict(env)
    env.update(LD_LIBRARY_PATH=str(setup/'deps/root/usr/lib/x86_64-linux-gnu') +
               ((':'+env['LD_LIBRARY_PATH']) if env.get('LD_LIBRARY_PATH') else ''),
               VK_ICD_FILENAMES=str(setup/'deps/nvidia-egl-icd.json'), VK_DRIVER_FILES=str(setup/'deps/nvidia-egl-icd.json'))
    for sub in ('attempts', 'receipts', 'builds'):
        (root/sub).mkdir(exist_ok=True)
    py = str(offline/'venv/bin/python')
    results = []
    configs = {}
    for case in matrix['cases']:
        h, w, seed = key(case)
        tag = f'H{h}-R{w}'
        if tag not in configs:
            if (h,w) == (10,'0.1'):
                artifact = offline/'artifact'
                cpu = offline/'cpu-verify/cpu_verification.json'
                require(sha(artifact/'build.json') == '844ace359af1961e9baab8f5d4ba6c6e9da3596cdd524d7d6722d33836182611',
                        'prior Linux build manifest mismatch')
            else:
                marker = root/'builds'/f'{tag}.json'
                if marker.exists():
                    build = Path(read(marker)['path'])
                    require(build.parent == root/'builds', 'invalid build receipt path')
                else:
                    build = root/'builds'/f'{tag}-{uuid4().hex[:12]}'
                    build.mkdir()
                    print(f'BUILD {tag} {build}', flush=True)
                    with (build/'build.log').open('xb') as log:
                        subprocess.run([py, '-B', str(code/'build_native.py'), '--source', str(offline/'acados'),
                                        '--core', str(offline/'core'), '--renderer', str(offline/'t_renderer'),
                                        '--out', str(build/'artifact'), '--horizon', str(h), '--weight', w],
                                       env=build_env, stdout=log, stderr=subprocess.STDOUT, check=True)
                    with (build/'cpu.log').open('xb') as log:
                        subprocess.run([py, '-B', str(code/'verify_native.py'), '--artifact', str(build/'artifact'),
                                        '--build-sha256', sha(build/'artifact/build.json'), '--horizon', str(h),
                                        '--weight', w, '--out', str(build/'cpu-verify')],
                                       env=build_env, stdout=log, stderr=subprocess.STDOUT, check=True)
                    write(marker, dict(path=str(build)))
                artifact, cpu = build/'artifact', build/'cpu-verify/cpu_verification.json'
            build_pin = sha(artifact/'build.json')
            build_row = dict(read(artifact/'build.json'), manifest_sha256=build_pin)
            verify = read(cpu)
            require(verify['passed'] is True and verify['native_identity'] == build_row and
                    sha(artifact/build_row['library']) == build_row['library_sha256'] and
                    sha(artifact/'ocp.json') == build_row['ocp_sha256'] and
                    build_row['generator_sha256'] == code_pins['build_native.py'], 'native build/CPU gate mismatch')
            configs[tag] = (artifact, build_pin, build_row, cpu)
        artifact, build_pin, build_row, cpu = configs[tag]
        record = root/'receipts'/f'{tag}-{seed}.json'

        def validate(attempt):
            require(not (attempt/'failure.json').exists(), 'attempt has failure marker')
            m, summary, episode = (read(attempt/name) for name in ('manifest.json','summary.json','episode.json'))
            require(m == dict(unscored=True, case=case, steps=matrix['horizon_steps'], timeout_s=1200,
                               archive_sha256=archive_pin, build=build_row, code_sha256=code_pins,
                               bridge_sha256=bridge_pins, matrix_sha256=matrix_pin), 'case/manifest pins differ')
            require(read(attempt/'native_identity.json') == build_row, 'worker loaded a different native library')
            require(episode == {k:v for k,v in summary.items() if k != 'elapsed_wall_s'} and
                    all(summary.get(k) == v for k,v in case.items()) and
                    summary['unscored'] is True and summary['requested_horizon_steps'] == matrix['horizon_steps'] and
                    1 <= summary['frames'] <= matrix['horizon_steps'] and
                    (summary['termination'] != 'horizon' or summary['frames'] == matrix['horizon_steps']),
                    'episode receipt mismatch')
            audit = audit_episode(attempt/'trace.jsonl', summary)
            return dict(attempt=str(attempt), summary=summary, audit=audit,
                        manifest_sha256=sha(attempt/'manifest.json'), summary_sha256=sha(attempt/'summary.json'))

        if record.exists():
            receipt = read(record)
            require(receipt == validate(Path(receipt['attempt'])), 'completed receipt changed')
        else:
            receipt = None
            if (h,w,seed) == (10,'0.1',7241100):
                try:
                    receipt = validate(args.legacy.resolve(strict=True))
                except (OSError, ValueError, KeyError) as exc:
                    print(f'Legacy cell not reusable: {exc}', flush=True)
            if receipt is None:
                require(shutil.disk_usage(root).free >= 8 * 1024**3, 'free disk below 8 GiB stop threshold')
                run_id = f'nmpc-{seed}-{tag}-{uuid4().hex[:12]}'
                attempt = root/'attempts'/run_id
                print(f'START {tag} {seed} {attempt}', flush=True)
                with (setup/'validate.lock').open('ab') as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    subprocess.run([str(isaac/'python.sh'), '-B', str(code/'development.py'), '--isaac-python',
                                    str(isaac/'python.sh'), '--archive', str(archive), '--run-root', str(root/'attempts'),
                                    '--run-id', run_id, '--scenario', str(seed), '--horizon', str(h), '--weight', w,
                                    '--artifact', str(artifact), '--build-sha256', build_pin, '--timeout', '1200'],
                                   cwd=isaac, env=env, pass_fds=(lock.fileno(),), check=True)
                receipt = validate(attempt)
            write(record, receipt)
        row = receipt['summary']
        results.append(row)
        print(f'DONE {len(results)}/48 {tag} {seed} {row["elapsed_wall_s"]:.1f}s '
              f'fallbacks={row["fallback_steps"]}/{row["frames"]}', flush=True)
    horizon, weight = select(results)
    artifact, pin, build, cpu = configs[f'H{horizon}-R{weight}']
    write(root/'selection.json', dict(horizon=horizon, weight=weight, artifact=str(artifact),
                                     build_manifest_sha256=pin, build=build, cpu_verification_sha256=sha(cpu),
                                     receipts=len(results)))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ('bundle','offline','root','legacy'):
        p.add_argument('--'+flag, required=True, type=Path)
    run(p.parse_args())
