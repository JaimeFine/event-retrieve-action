"""Assemble verified evidence, audit pairing and emit the two follow-up tables."""
import argparse
from collections import Counter
import json
import re
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tarfile
import time

from verify_batch import sha, verify

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(CODE/'external_scored'))
from protocol import canonical, schedule
from analyze import CORE_SCORES, load_external, report
from bridge import compare_draws


MANIFESTS = dict(nmpc='8600ecb9f9e62b9765338c2c1685863fd13bb85532634bd9a946db88c8ef2c17',
                 navrl='d75f79447996104dda873a88c404e34ae67b04f8ce8196eab604c7dce0d1f48e')


def read(path):
    return json.loads(path.read_bytes())


def verified_extract(pack, destination, zstd, members):
    receipt = verify(pack,zstd)
    with subprocess.Popen([zstd,'-q','-dc',str(pack)],stdout=subprocess.PIPE) as decoder:
        with tarfile.open(fileobj=decoder.stdout,mode='r|') as archive:
            for entry in archive:
                if entry.name == 'evidence-member-sha256.json':
                    continue
                if entry.name in members:
                    raise ValueError(f'member in multiple packages: {entry.name}')
                members.add(entry.name)
                parts = PurePosixPath(entry.name).parts
                if any(not p or ':' in p or '\\' in p or p.endswith(('.', ' ')) for p in parts):
                    raise ValueError(f'unsafe member {entry.name}')
                path = destination.joinpath(*parts)
                path.parent.mkdir(parents=True,exist_ok=True)
                if path.resolve() != path:
                    raise ValueError(f'aliased output: {path}')
                with path.open('xb') as file:
                    shutil.copyfileobj(archive.extractfile(entry),file)
        while decoder.stdout.read(1024*1024):
            pass
        if decoder.wait():
            raise ValueError('decompression failed')
    return receipt


def later_draws(result, arm_root, draw_root):
    counts = Counter()
    cases = []
    for row in result:
        level, seed = row['difficulty'], row['scenario']
        core = read(draw_root/f'{level}-{seed}.json')
        case = arm_root/level/str(seed)
        receipt = read(case/'complete.json')
        trace = case/receipt['attempt']/'trace.jsonl'
        with trace.open('rb') as file:
            draws = [draw for line in file for draw in json.loads(line)['spawn_draws']]
        common = {}
        for phase, cut in (('first',lambda key:key[0]==0), ('later', lambda key:key[0]!=0)):
            ledgers = [[d for d in group if cut(d['key'])] for group in (core['draws'],draws)]
            common[phase] = compare_draws(ledgers)
            counts[f'{phase}_shared_keys'] += common[phase]
            counts[f'{phase}_pairs_with_at_least_one_shared_key'] += bool(common[phase])
        cases.append(dict(difficulty=level,scenario=seed,shared=common,core_draws=len(core['draws']),external_draws=len(draws)))
    return dict(coverage=dict(counts),cases=cases)


def render(result):
    def number(value):
        return '—' if value is None else f'{value:.4f}'
    def percent(value):
        return '—' if value is None else f'{100*value:.2f}%'
    labels = dict(nmpc='Native dynamic NMPC H10/R0.1',navrl='NavRL-3D with repaired native shield')
    lines = ['# ERA external-arm follow-up', '',
             'The core ERA results were already known when these follow-up arms were specified. The NavRL arm used observable rays and tracks. The comparison shares the scenario, world, scoring rules, and paired analysis.',
             '', 'Dense safe-progress averages each completed episode equally. Incident counts are summed over episodes with the archived terminal-frame ordering. Differences are external minus frozen Episode 100 ERA. The 95% percentile intervals resample whole matched scenarios within difficulty. Rates use frames for NMPC and attempted shield calls for NavRL.', '']
    for level in ('medium','extreme'):
        lines += [f'## {level.capitalize()}', '',
                  '| Method | Episodes | Dense mean ± sample SD | Goals | Warnings | Collisions | Hover fallback | Deadline misses | Shield interventions | Shield failures | Paired difference [95% CI] |',
                  '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
        for arm, label in labels.items():
            row = result['arms'][arm]['results'][level]
            ci = row['paired_95_percentile_interval']
            interval = f'[{number(ci[0])}, {number(ci[1])}]' if ci else '—'
            lines.append(f'| {label} | {row["episodes"]} | {number(row["dense_mean"])} ± {number(row["dense_sample_sd"])} | '
                         f'{row["goals"]} | {row["warnings"]} | {row["collisions"]} | '
                         f'{percent(row["fallback_frame_rate"])} | {percent(row["deadline_frame_rate"])} | '
                         f'{percent(row["shield_intervention_per_call"])} | {percent(row["shield_failure_per_call"])} | '
                         f'{number(row["paired_mean"])} {interval} |')
        lines.append('')
        for arm, label in labels.items():
            data = result['arms'][arm]['results'][level]
            if data['missing_ids']:
                lines.append(f'- {label} has {data["matched"]} available pairs. Missing IDs are `{data["missing_ids"]}`. See comparison.json for cause and log references.')
        lines.append('')
    return '\n'.join(lines) + '\n'


def await_inventory(batches, zstd):
    """Final may arrive before the last data chunk when they become visible together."""
    stop = time.monotonic() + 7200
    while time.monotonic() < stop:
        if all((batches/f'{arm}-control.tar.verified.json').is_file() for arm in MANIFESTS):
            required = set()
            planned = set(schedule())
            for arm in MANIFESTS:
                log = 'nmpc.log' if arm=='nmpc' else 'navrl-retry.log'
                content = subprocess.check_output(['tar','-xOf',str(batches/f'{arm}-control.tar.zst'),log],text=True)
                for m in re.finditer(rf'^(?:DONE|START) {arm} \d+/160 (medium|extreme)/(\d+)',content,re.M):
                    level, seed = m[1], int(m[2])
                    if (level,seed) not in planned:
                        raise ValueError('unexpected case in returned launcher log')
                    first = 7242000 if level=='medium' else 9242000
                    required.add(f'{arm}-{level}-{first+((seed-first)//20)*20}.tar.verified.json')
            if all((batches/name).is_file() for name in required):
                return
        time.sleep(15)
    raise TimeoutError('verified terminal bundle arrived but one or more required archives have not returned')


def assemble(args):
    await_inventory(args.batches,args.zstd)
    destination = args.output.absolute()
    if destination.resolve() != destination:
        raise ValueError('aliased destination')
    destination.mkdir(exist_ok=False)
    root = destination/'returned'
    root.mkdir()
    members = set()
    packs = [verified_extract(pack,root,args.zstd,members) for pack in sorted(args.batches.glob('*.tar.zst'))]
    if not (root/'final-after-retry').exists():
        raise ValueError('still waiting for the final execution marker')
    if sha(args.core) != CORE_SCORES:
        raise ValueError('archived core score digest differs')
    core = [(r['difficulty'],r['scenario'],r['score']) for r in read(args.core)['episodes'] if r['arm']=='era_ep100']
    refs = {(r['difficulty'],r['scenario']):r['shared'] for r in read(args.references)['cases']}
    if list(refs) != schedule() or read(args.draws/'complete.json')['cases'] != len(refs):
        raise ValueError('invalid shared reference set')
    results = dict(status=(root/'final-after-retry').read_text().strip(),archive_inventory=packs,arms={})
    for arm,pin in MANIFESTS.items():
        exit_file = root/('nmpc.exit' if arm=='nmpc' else 'navrl-retry.exit')
        exit_code = int(exit_file.read_text())
        manifest_file = root/f'{arm}.manifest.json'
        if sha(manifest_file) != pin:
            raise ValueError('frozen external manifest hash mismatch')
        manifest = read(manifest_file)
        if sha(args.references) != manifest['references_sha256']:
            raise ValueError('pair references differ from manifest')
        rows = load_external(root/arm,manifest,refs)
        if exit_code == 0 and len(rows) != 160:
            raise ValueError('clean exit without 160 unique receipts')
        rows_by_case = {(r['difficulty'],r['scenario']):r for r in rows}
        missing = []
        for level,seed in schedule():
            if (level,seed) in rows_by_case:
                continue
            attempts = root/arm/level/str(seed)
            failures = [dict(path=p.relative_to(root).as_posix(),error=read(p).get('error'))
                        for p in attempts.glob('attempt-*/failure.json')]
            missing.append(dict(difficulty=level,scenario=seed,failures=failures,
                                cause='technical attempt failed' if failures else 'arm stopped before case'))
        results['arms'][arm] = dict(manifest_sha256=pin,exit_code=exit_code,receipts=len(rows),missing=missing,
                                    results=report(rows,core,manifest['analysis']),
                                    exogenous=later_draws(rows,root/arm,args.draws))
    with (destination/'comparison.json').open('xb') as out:
        out.write(canonical(results)+b'\n')
    with (destination/'comparison.md').open('x',encoding='utf-8') as out:
        out.write(render(results))
    print({arm:summary['receipts'] for arm,summary in results['arms'].items()},results['status'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('batches','core','references','draws','output'):
        parser.add_argument('--'+name,required=True,type=Path)
    parser.add_argument('--zstd',default='zstd')
    assemble(parser.parse_args())
