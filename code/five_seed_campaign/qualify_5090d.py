"""Qualify the campaign flight path on four previously used unscored scenarios."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import time

from campaign import ARMS, Engine, Unit, inventory, need, put, read, sha, verify_bundle, verify_files
from checkpoints import Checkpoints

CASES = (('medium', 7241000, ARMS[0]), ('medium', 7241000, ARMS[1]),
         ('extreme', 9241000, ARMS[1]), ('extreme', 9241000, ARMS[0]))
GPU = 'NVIDIA GeForce RTX 5090 D'


def profile(root, isaac, marker):
    import torch
    from worker import c, runtime_profile
    x = torch.tensor([2.], device='cuda') * 3
    need(torch.cuda.device_count() == 1 and torch.cuda.get_device_name() == GPU and x.item() == 6.,
         'CUDA kernel or device identity check failed')
    out = root / 'isaac-probe'
    out.mkdir()
    app = c.kit_app(out)
    try:
        import omni.kit.app
        kit = omni.kit.app.get_app().get_build_version()
        model, uuid, driver = [s.strip() for s in subprocess.check_output([
            'nvidia-smi', '--query-gpu=name,uuid,driver_version', '--format=csv,noheader,nounits'], text=True).strip().split(',')]
        need(model == GPU, 'GPU model changed during probe')
        put(root / 'runtime_candidate.json', dict(gpu_name=model, gpu_uuid=uuid, driver=driver,
            isaac_build=marker.read_text().strip(), kit_build=kit, isaac=runtime_profile(), cpu=runtime_profile(),
            isaac_version_file=str(marker), isaac_version_file_sha256=sha(marker), isaac_python_sha256=sha(isaac),
            cpu_python_sha256=sha(isaac), isaac_engine_sha256=sha(isaac.parent / 'kit/python/bin/python3'),
            curriculum_resume='stage-start-only'))
    finally:
        app.close()


def fixture(root):
    from worker import runtime_profile
    runtime_profile()
    base = root / 'recovery-fixture'
    base.mkdir()
    store = base / 'checkpoint'
    binding = {'seed': 7260100, 'recipe': 'synthetic recovery test'}
    ck = Checkpoints(store, binding)
    ck.save(1, lambda stream: stream.write(b'committed epoch 1'))
    child = f'from pathlib import Path\nimport time\nfrom checkpoints import Checkpoints\ns=Checkpoints(Path({str(store)!r}), {binding!r})\ndef write(f):\n f.write(b"partial")\n f.flush()\n time.sleep(20)\ns.save(2, write)\n'
    # Invoke the same GNU timeout process-group utility used by the supervisor.
    result = subprocess.run(['timeout', '--kill-after=2s', '3s', os.environ['ERA_QUAL_PY'], '-B', '-c', child],
                            env={**os.environ, 'PYTHONPATH': str(Path(__file__).parent)})
    need(result.returncode == 124 and ck.latest()[0] == 1 and len(list(store.glob('payload-*.pt'))) == 2,
         'timeout did not preserve the previous checkpoint and a partial payload')
    ck.save(2, lambda stream: stream.write(b'recovered epoch 2'))
    job = Unit(7260100, 'flight', 'medium', 7241000, ARMS[0])
    ledger = Engine(base, {'sha': 'unscored-interruption-fixture'}, [job])
    old = ledger.reserve(job)
    put(old / 'process.json', {'interrupted': True, 'exit_code': 124})
    (old / 'trace.partial').write_text(str(job.scenario))
    def finish(unit, attempt):
        need(unit == job and attempt != old, 'wrong resumed flight identity')
        put(attempt / 'fixture.json', dict(scenario=unit.scenario))
        put(attempt / 'receipt.json', dict(unit=unit.key, artifacts=inventory(attempt,['fixture.json'])))
    ledger.run(finish, resume=True)
    need(ledger.scan()['complete'] == 1 and (old / 'trace.partial').is_file(), 'receipt recovery failed')
    put(root / 'recovery.json', dict(timeout_exit=124, previous_epoch=1, resumed_epoch=2,
        interrupted_flight=job.key, prior_attempt_preserved=True))


def flight(bundle, root, index):
    from worker import fly
    difficulty, scenario, arm = CASES[index]
    model_inputs = {}
    for key in ('curriculum', 'bc'):
        previous = bundle / 'reuse' / key
        record = read(previous / 'receipt.json')
        verify_files(previous, record['artifacts'])
        model_inputs[key] = dict(out=str(previous), model_hashes=record['artifacts'])
    path = root / f'flight-{index}'
    reference = None
    if index % 2:
        prev = root / f'flight-{index-1}'
        receipt = read(prev / 'receipt.json')
        reference = dict(out=str(prev), files=receipt['artifacts'], receipt_sha256=sha(prev / 'receipt.json'))
    unit = Unit(7260100, 'flight', difficulty, scenario, arm)
    old = Path.cwd()
    os.chdir(path)
    def publish(result):
        need(result['flight']['decisions'] > 0, 'no detected frame tested actual inference')
        for name in result['artifacts']:
            with (path / name).open('rb') as stream:
                os.fsync(stream.fileno())
        put(path / 'receipt_candidate.json', dict(unscored=True, difficulty=difficulty, scenario=scenario, arm=arm, **result))
    try:
        fly(dict(source=str(bundle / 'source'), train=model_inputs, reference=reference),
            path, unit, read(root / 'runtime.json'), publish)
    finally:
        os.chdir(old)


def supervise(bundle, root, isaac, marker):
    files = read(bundle / 'manifest.json')['files']
    verify_bundle(bundle, files)
    root.mkdir()
    subprocess.run(['timeout', '--kill-after=8s', '120s', str(isaac), '-B', __file__, str(bundle), str(root),
                    str(isaac), str(marker), '--probe'], check=True)
    put(root / 'runtime.json', read(root / 'runtime_candidate.json'))
    fixture(root)
    summaries = []
    for i in range(len(CASES)):
        out = root / f'flight-{i}'
        out.mkdir()
        start = time.monotonic()
        with (out / 'console.log').open('xb') as console:
            result = subprocess.run(['timeout', '--kill-after=8s', '240s', str(isaac), '-B', __file__, str(bundle),
                str(root), str(isaac), str(marker), '--index', str(i)], stdout=console, stderr=subprocess.STDOUT)
        elapsed = time.monotonic() - start
        put(out / 'process.json', dict(returncode=result.returncode, wall_seconds=elapsed))
        result.check_returncode()
        receipt = read(out / 'receipt_candidate.json')
        verify_files(out, receipt['artifacts'])
        put(out / 'receipt.json', receipt)
        summaries.append(dict(case=CASES[i], worker_seconds=elapsed, receipt_sha256=sha(out / 'receipt.json'), **receipt['flight']))
        print(f"{i} {CASES[i]} {elapsed:.3f}s {receipt['flight']['steps']} steps {receipt['flight']['termination']}", flush=True)
    put(root / 'timing.json', dict(unscored=True, workers=summaries, evaluation_hours=400*sum(r['worker_seconds'] for r in summaries)/3600,
        artifacts=inventory(root, ['runtime.json', 'recovery.json', *(f'flight-{i}/receipt.json' for i in range(len(CASES)))])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('bundle', 'root', 'isaac', 'marker'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--index', type=int, choices=range(len(CASES)))
    args = parser.parse_args()
    if args.probe:
        profile(args.root, args.isaac, args.marker)
    elif args.index is not None:
        flight(args.bundle, args.root, args.index)
    else:
        supervise(args.bundle, args.root, args.isaac, args.marker)
