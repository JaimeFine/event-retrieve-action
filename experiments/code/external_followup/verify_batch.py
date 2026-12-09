"""Validate a returned zstd evidence batch before any extraction or analysis."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess
import tarfile


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def verify(path, zstd):
    check = path.with_suffix('.sha256').read_text(encoding='ascii').split()
    if check != [sha(path),path.name]:
        raise ValueError('archive SHA-256/name mismatch')
    pins = None
    content = {}
    total = 0
    with subprocess.Popen([zstd,'-q','-dc',str(path)],stdout=subprocess.PIPE) as decoder:
        with tarfile.open(fileobj=decoder.stdout,mode='r|') as tar:
            for member in tar:
                p = PurePosixPath(member.name)
                if not member.isfile() or p.is_absolute() or '..' in p.parts or '\\' in member.name:
                    raise ValueError(f'invalid member: {member.name}')
                stream = tar.extractfile(member)
                if member.name == 'evidence-member-sha256.json':
                    if pins is not None:
                        raise ValueError('duplicate member pin inventory')
                    pins = json.load(stream)
                else:
                    if member.name in content:
                        raise ValueError(f'duplicate member: {member.name}')
                    content[member.name] = hashlib.file_digest(stream,'sha256').hexdigest()
                    total += member.size
        while decoder.stdout.read(1024*1024):
            pass
        if decoder.wait():
            raise ValueError('zstd integrity check failed')
    if content != pins:
        raise ValueError(f'member coverage/hash differs: {set(content).symmetric_difference(pins or {})}')
    receipts = sorted(n for n in content if n.count('/') == 3 and n.endswith('/complete.json'))
    return dict(archive=path.name, bytes=path.stat().st_size, member_bytes=total,
                members=len(content), cases=receipts, sha256=check[0])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('archives',nargs='+',type=Path)
    p.add_argument('--zstd',default='zstd')
    args=p.parse_args()
    for path in args.archives:
        print(json.dumps(verify(path,args.zstd),sort_keys=True))
