"""Construct and verify the residual RTX 4090 schedule without restaging flight traces."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
import tarfile
from collections import defaultdict

ORIGIN = '74b4133b102e58d99fb0810c8c23e87ac8cc1c261100897e9df2b8fe2d2acdb1'
ARCHIVE = 'ffa73193f186cc4d2f98b57ee7119a2ffef9203bc869fd39a5af641f28ecaafa'
FIT_SEEDS = {7261100, 7262100, 7263100, 7265100}
EXPORT_SHA = '56f65edab27511c074d56bdf5442ad31abedae7149d003b4e1107b4bc298f42b'
TARGET_GPU = 'NVIDIA GeForce RTX 4090'
FIT_MODELS = {'bc': {'bc_policy.pt'}, 'curriculum': {'agent_finetuned_99.pt', 'knowledge_bank_snapshot_99.pt'},
              'pretrain': {'agent_pretrained.pt'}}
MEMBER = re.compile(r'run/units/([^/]+)/attempt-([0-9]{4})/([^/]+)')


def check(value, why):
    if not value:
        raise ValueError(why)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def canonical(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()


def base(bundle):
    check(sha(bundle/'manifest.json') == ORIGIN, 'not the pinned 5090 D campaign bundle')
    manifest = read(bundle/'manifest.json')
    name = '_era_5090d_control_plane'
    p = 'code/five_seed_campaign/campaign.py'
    check(sha(bundle/p) == manifest['files'][p], 'original control-plane hash mismatch')
    spec = importlib.util.spec_from_file_location(name, bundle/p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod, mod.check_manifest(bundle)


def plan(control, manifest, export):
    check(export['manifest_sha256'] == ORIGIN and export['partial_campaign'] is True and
          export['uncommitted_included'] is False, 'not the committed matched-pair export')
    check({int(s) for s in export['complete_training_pairs']} == FIT_SEEDS, 'unexpected training roots')
    jobs = list(control.schedule(manifest['seeds']))
    by_key = {j.key: j for j in jobs}
    groups = defaultdict(dict)
    for path, digest in export['files'].items():
        check(re.fullmatch('[0-9a-f]{64}', digest), f'invalid digest: {path}')
        match = MEMBER.fullmatch(path)
        if match:
            key, attempt, filename = match.groups()
            check(key in by_key, f'unknown original unit: {key}')
            g = groups[key].setdefault(attempt, {})
            g[filename] = digest
    done = {}
    kept = []
    for key, attempts in groups.items():
        check(len(attempts) == 1, f'multiple exported attempts: {key}')
        attempt, files = next(iter(attempts.items()))
        check({'attempt.json','process.json','commit.json','receipt.json'} <= files.keys(), f'unsealed unit: {key}')
        job = by_key[key]
        if job.arm:
            check({'trace.jsonl.gz','pre_action.json'} <= files.keys(), f'missing original flight evidence: {key}')
        else:
            check(FIT_MODELS[job.stage] <= files.keys() and 'pilot_receipt.json' in files, f'incomplete fit: {key}')
            kept.extend(f'run/units/{key}/attempt-{attempt}/{name}' for name in files)
        done[key] = {'attempt': f'attempt-{attempt}', 'receipt_sha256': files['receipt.json'],
                     'commit_sha256': files['commit.json']}
    fit_expected = {j.key for j in jobs if not j.arm and j.seed in FIT_SEEDS}
    check({key for key in done if not by_key[key].arm} == fit_expected, 'training lineage is incomplete')
    firsts = [j for j in jobs if j.first]
    check(all((j.key in done) == (j.first in done) for j in firsts), 'unmatched completed scenario')
    completed_pairs = sum(j.key in done for j in firsts)
    check(completed_pairs == export['complete_flight_pairs'] == 512 and
          completed_pairs*2 == export['flights'] == 1024, 'unexpected completed flight denominator')
    remaining = [j for j in jobs if j.key not in done]
    check({j.seed for j in remaining if not j.arm} == {7264100} and
          sum(bool(j.arm) for j in remaining) == 576, 'unexpected residual schedule')
    carry = {'origin_manifest_sha256': ORIGIN, 'verified_export_sha256': ARCHIVE, 'target_gpu': TARGET_GPU,
             'carried_training_seeds': sorted(FIT_SEEDS), 'completed_original_pairs': completed_pairs,
             'completed_original_units': done, 'remaining_units': [j.key for j in remaining],
             'remaining_fit_stages': sum(not j.arm for j in remaining), 'remaining_flights': 576,
             'measured_mix_seconds': control.predicted(remaining),
             'resume_equivalent_free_disk_bytes': max(control.UNIT_FREE, int(control.DISK*(.2+.8*len(remaining)/len(jobs))))}
    kept.extend(p for p in export['files'] if not p.startswith('run/units/'))
    return carry, sorted(kept)


def verify_and_copy(archive, index, keep, out=None, optional=()):
    """Hash every regular member; write only an explicit, safe subset into scratch."""
    keep = set(keep)
    check(keep <= index.keys(), 'selection outside export inventory')
    seen = set()
    with tarfile.open(archive, 'r:') as tar:
        for m in tar:
            name = m.name.removeprefix('./')
            if m.isdir():
                continue
            path = PurePosixPath(name)
            check(m.isfile() and not path.is_absolute() and '\\' not in name and '..' not in path.parts and
                  ':' not in name and path.as_posix() == name and name in index and name not in seen,
                  f'extra, unsafe or duplicate archive member: {name}')
            seen.add(name)
            stream = tar.extractfile(m)
            digest = hashlib.sha256()
            dest = out.joinpath(*path.parts) if out is not None and name in keep else None
            if dest is not None:
                dest.parent.mkdir(parents=True, exist_ok=True)
            with stream, (dest.open('xb') if dest else _Sink()) as w:
                for data in iter(lambda: stream.read(1 << 20), b''):
                    digest.update(data)
                    w.write(data)
            check(digest.hexdigest() == index[name], f'export member hash mismatch: {name}')
    check(index.keys() - seen <= set(optional), 'export missing inventoried members')
    return seen


class _Sink:
    def __enter__(self): return self
    def __exit__(self, *_): pass
    def write(self, _): pass


def package(bundle, manifest, export_path, archive, output, carry, kept):
    export = read(export_path)
    # The archive includes EXPORT.json, which is intentionally not self-inventoried.
    index = dict(export['files'], **{'EXPORT.json': sha(export_path)})
    check(sha(archive) == ARCHIVE, 'archive incomplete or SHA-256 mismatch')
    check(not output.exists(), f'refuse to overwrite {output}')
    scratch = output.with_name(output.name+'.pending')
    scratch.mkdir()
    try:
        seen = verify_and_copy(archive, index, [*kept, 'EXPORT.json'], scratch/'origin', optional=('EXPORT.json',))
        if 'EXPORT.json' not in seen:
            shutil.copyfile(export_path, scratch/'origin/EXPORT.json')
        carry['staged_origin_files'] = {p: index[p] for p in [*kept, 'EXPORT.json']}
        carry['source_bundle_manifest_sha256'] = sha(bundle/'manifest.json')
        with (scratch/'carry_forward.json').open('xb') as f:
            f.write(canonical(carry))
        scratch.rename(output)
    except BaseException:
        shutil.rmtree(scratch)
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle', type=Path, required=True)
    p.add_argument('--export', type=Path, required=True)
    p.add_argument('--archive', type=Path)
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    check(sha(a.export) == EXPORT_SHA, 'export index hash mismatch')
    c, m = base(a.bundle)
    carry, kept = plan(c, m, read(a.export))
    check((a.archive is None) == (a.out is None), 'supply both --archive and --out to verify/stage the carry')
    if a.out is not None:
        package(a.bundle, m, a.export, a.archive, a.out, carry, kept)
    print(json.dumps({k: v for k, v in carry.items() if k not in {'completed_original_units', 'remaining_units', 'staged_origin_files'}}, indent=2))
    print('Checkpoint package published' if a.out else 'Inventory-only plan; no checkpoint bytes verified by this command.')


if __name__ == '__main__':
    main()


