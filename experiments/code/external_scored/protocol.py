"""Frozen schedule and shared-world pairing for the external follow-up."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import tarfile

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE/'sim_bridge'), str(CODE/'scored_eval')]
from bridge import canonical, digest, pair_evidence
from metrics import score

CORE_ARCHIVE_SHA = 'cbfb1c8e6d94e113ad884318df6150edb0d0d5c4a32ef0071f34e4ff3362d5c3'
CORE_MANIFEST_SHA = 'f6f7acd0c8754510f400e074e25b2373d209be710dcbae994b839bf3ccf8300f'
CORE_SCHEDULE_SHA = 'ce16d7260fb618f48a941cdc83c6aab22e13a33b8a1a31285082f57a2d85fffa'
PREFIX = 'era-scored-runs/era-scored-v1'
OBSERVATIONS = {'events', 'radii_m', 'object_ids', 'sensor'}


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def schedule():
    return [(level, seed) for level, first in (('medium', 7242000), ('extreme', 9242000))
            for seed in range(first, first + 80)]


def pair(pre, expected=None):
    result = {}
    for name in ('reset', 'first_action', 'exogenous'):
        section = pre[name].copy()
        if name != 'exogenous':
            for field in OBSERVATIONS:
                section.pop(field, None)
            if 'sensors' in section:
                section['sensors'] = {k:v for k,v in section['sensors'].items() if k != 'device'}
        result[name] = digest(section)
    if expected is not None and expected != result:
        bad = [key for key in result if result[key] != expected.get(key)]
        raise ValueError(f'core pairing mismatch {bad}: expected {expected}, observed {result}')
    return result


def paired(rows, core, expected):
    def index(sequence):
        result = {}
        for level, seed, value in sequence:
            key = level, seed
            if key in result:
                raise ValueError(f'duplicate episode {key}')
            result[key] = value
        if result.keys() - set(expected):
            raise ValueError('unexpected episode')
        return result
    followup, baseline = index(rows), index(core)
    differences = [(level, seed, followup[level, seed]-baseline[level, seed])
                   for level, seed in expected if (level, seed) in followup and (level, seed) in baseline]
    return differences, [key for key in expected if key not in followup or key not in baseline]


def prepare(archive):
    if sha(archive) != CORE_ARCHIVE_SHA:
        raise ValueError('unexpected core archive hash')
    by_case, receipts, run = {}, {}, None
    with tarfile.open(archive, 'r|gz') as source:
        for entry in source:
            if entry.name == f'{PREFIX}/run.json':
                if run is not None:
                    raise ValueError('duplicate core run identity')
                run = json.load(source.extractfile(entry))
            match = re.fullmatch(f'{PREFIX}/(medium|extreme)/(\\d+)/era_ep100/(complete.json|attempt-[a-f0-9]+/pre_action.json)', entry.name)
            if not match:
                continue
            level, seed, relative = match.groups()
            cases = receipts if relative == 'complete.json' else by_case
            key = level, int(seed)
            if key in cases:
                raise ValueError(f'duplicate core member: {entry.name}')
            blob = source.extractfile(entry).read()
            cases[key] = (entry.name, hashlib.sha256(blob).hexdigest(), json.loads(blob))
    if (run['fixture'] is not False or run['manifest_sha256'] != CORE_MANIFEST_SHA or
            run['schedule_sha256'] != CORE_SCHEDULE_SHA or digest(run['schedule']) != CORE_SCHEDULE_SHA or
            [(c['difficulty'], c['scenario']) for c in run['schedule']] != schedule() or
            set(by_case) != set(receipts) or set(by_case) != set(schedule())):
        raise ValueError('core qualification or coverage mismatch')
    refs = []
    for level, seed in schedule():
        key = level, seed
        member, raw_hash, data = by_case[key]
        receipt_member, receipt_hash, receipt = receipts[key]
        if (member.split('/')[-2] != receipt['attempt'] or raw_hash != receipt['pre_action_sha256'] or
                data['digests'] != pair_evidence(*(data[name] for name in ('reset','first_action','exogenous'))) or
                (data['exogenous']['difficulty'], data['exogenous']['scenario']) != key):
            raise ValueError(f'core receipt/snapshot mismatch for {key}')
        refs.append(dict(difficulty=level, scenario=seed, member=member, member_sha256=raw_hash,
                         receipt=receipt_member, receipt_sha256=receipt_hash, shared=pair(data)))
    return dict(core_archive_sha256=CORE_ARCHIVE_SHA, core_manifest_sha256=CORE_MANIFEST_SHA,
                core_schedule_sha256=CORE_SCHEDULE_SHA, cases=refs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('core', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = prepare(args.core)
    with args.output.open('xb') as output:
        output.write(canonical(result)+b'\n')
    print(len(result['cases']), sha(args.output))
