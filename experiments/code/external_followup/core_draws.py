"""Extract verified core ERA keyed draws for later shared-key matching."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import statistics
import tarfile

FULL_SHA = 'cb2d2b8ad310d2429b47397a5baf9b86d450add1511568351900d28c379c7ada'
TRACE_PATTERN = re.compile(r'era-scored-runs/era-scored-v1/(medium|extreme)/(\d+)/era_ep100/attempt-[a-f0-9]+/trace.jsonl\Z')


def scan(path, output):
    if not output.is_dir() or any(output.iterdir()):
        raise ValueError('use a fresh output directory')
    with path.open('rb') as raw:
        if hashlib.file_digest(raw,'sha256').hexdigest() != FULL_SHA:
            raise ValueError('full core evidence archive SHA-256 mismatch')
    n = 0
    wall_times = []
    with tarfile.open(path,'r|gz') as source:
        pending = {}
        for member in source:
            match = TRACE_PATTERN.fullmatch(member.name)
            if not match:
                if (member.name.endswith('/era_ep100/complete.json') and member.isfile()):
                    receipt = json.load(source.extractfile(member))
                    if 'worker_wall_seconds' in receipt:
                        wall_times.append(receipt['worker_wall_seconds'])
                continue
            level, seed = match.groups()
            expected = range(7242000,7242080) if level=='medium' else range(9242000,9242080)
            if int(seed) not in expected:
                raise ValueError(f'unexpected ERA trace {member.name}')
            row_count = 0
            draws = []
            keys = set()
            raw_digest = hashlib.sha256()
            for line in source.extractfile(member):
                raw_digest.update(line)
                frame = json.loads(line)
                if frame['step'] != row_count:
                    raise ValueError('core trace step sequence mismatch')
                for draw in frame['spawn_draws']:
                    key = tuple(draw['key'])
                    if key in keys or key[0] != row_count:
                        raise ValueError('core draw identity mismatch')
                    keys.add(key)
                    draws.append(draw)
                row_count += 1
            case = dict(archive_sha256=FULL_SHA,member=member.name,trace_sha256=raw_digest.hexdigest(),
                        frames=row_count,difficulty=level,scenario=int(seed),draws=draws)
            with (output/f'{level}-{seed}.json').open('x',encoding='ascii') as out:
                json.dump(case,out,sort_keys=True,separators=(',',':'))
                out.write('\n')
            n+=1
    if n != 160:
        raise ValueError(f'incomplete full core trace set: {n}')
    with (output/'complete.json').open('x',encoding='ascii') as file:
        json.dump(dict(cases=n,archive_sha256=FULL_SHA),file)
    print(f'Verified source archive and read {n} ERA traces. Median ERA worker wall time {statistics.median(wall_times):.2f} s.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    scan(a.archive,a.output)
