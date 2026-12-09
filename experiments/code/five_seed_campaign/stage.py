"""Build a self-contained draft bundle on the laptop. This never approves it."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys

from campaign import ARMS, PANEL, POLICY, SEEDS, check_manifest, inventory, need, put, read, schedule, sha

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'code/training_repeat_pilot'))
import common as c
from pilot import expected_pins


def integers(x):
    if type(x) is int: yield x
    elif isinstance(x, (list,dict)):
        for item in (x.values() if isinstance(x,dict) else x): yield from integers(item)


def stage(out,route):
    out=out.resolve()
    base=ROOT/'issues/five_seed_campaign'
    need(out.parent==base and not out.exists(),'bundle must be a new directory directly under issues/five_seed_campaign')
    p48=ROOT/'issues/48h_preparation'
    d=ROOT/'issues/training_repeat_pilot'
    proposal=p48/'training.proposal.json'; proposal_csv=p48/'training.schedule.csv'
    plan=read(proposal)
    need(plan['seeds']==SEEDS and plan['scenarios']==PANEL and plan['arms']==list(ARMS) and plan['horizon']==2000
         and plan['archive_sha256']==POLICY['archive_sha256'],
         'unexpected training proposal')
    with proposal_csv.open(newline='') as f:
        expected=[(int(r['seed']),r['difficulty'],int(r['scenario']),r['arm']) for r in csv.DictReader(f)]
    need(expected==[(j.seed,j.difficulty,j.scenario,j.arm) for j in schedule(SEEDS) if j.arm],'training proposal schedule differs')
    seeds=SEEDS if route=='reuse' else [7265100,*SEEDS[1:]]
    historic=read(ROOT/'code/scored_eval/manifest.candidate.json')
    audit=set(integers(historic['seed_partitions']))|set(integers(historic['historical_audit']['observed_episode_seeds']))
    audit|=set(integers(read(ROOT/'issues/HELD_OUT_RUN_MANIFEST.proposed.json')['candidate_seeds']))|set(range(50))
    blocks=[set(range(s,s+100)) for s in seeds]
    panel=set(integers(PANEL))
    need(len(set.union(*blocks))==500 and not (set.union(*blocks)|panel)&audit and not set.union(*blocks)&panel,
         'proposed training blocks or evaluation scenario IDs overlap known historical IDs')
    deps=expected_pins()
    reuse={}
    if route=='reuse':
        out_of_tree=d/'seed7260100-era-01'
        subprocess.run([sys.executable,'-B',str(ROOT/'code/48h_preparation/reuse.py'),'--era-run',str(out_of_tree)],check=True)
        reuse={'pretrain':d/'seed7260100-local-pretrain/pretrain','curriculum':out_of_tree/'curriculum',
               'bc':d/'seed7260100-local-bc-retry2/bc'}
    out.mkdir()
    def copy(src,dest):
        p=out/dest; p.parent.mkdir(parents=True,exist_ok=True)
        with src.open('rb') as f,p.open('xb') as g: shutil.copyfileobj(f,g)
    for f in (*deps,'training_repeat_pilot/runtime_pins.json'):
        copy(ROOT/'code'/f,'code/'+f)
    for f in ('campaign.py','stage.py','worker.py','checkpoints.py','training.py','launch.sh'):
        copy(Path(__file__).parent/f,'code/five_seed_campaign/'+f)
    cp=out/'source'; cp.mkdir()
    source_pins=c.stage(ROOT/'evidence_archive/2026-11-24-local-v1/era-baseline.zip',cp)
    put(out/'source_pins.json',source_pins)
    copy(proposal,'planning/training.proposal.json'); copy(proposal_csv,'planning/training.schedule.proposed.csv')
    copy(p48/'TIMING_RESULT.md','planning/TIMING_RESULT.md')
    copy(p48/'era-first-paired-timing/timing.json','planning/timing.json')
    saved={}
    for stage_name,previous in reuse.items():
        r=read(previous/'receipt.json')
        names=['receipt.json','process.json',*r['artifacts']]
        names.append('progress.jsonl' if stage_name=='curriculum' else 'fresh_initialization.json')
        saved[stage_name]=inventory(previous,names)
        for f in names: copy(previous/f,f'reuse/{stage_name}/{f}')
    with (out/'schedule.csv').open('x',encoding='utf-8',newline='') as f:
        w=csv.writer(f); w.writerow(['seed','difficulty','scenario','arm'])
        w.writerows((j.seed,j.difficulty,j.scenario,j.arm) for j in schedule(seeds) if j.arm)
    files=inventory(out,[f.relative_to(out).as_posix() for f in out.rglob('*') if f.is_file()])
    put(out/'manifest.json',dict(schema=1,seed_one=route,seeds=seeds,policy=POLICY,files=files,
                               reuse_receipts={k:v['receipt.json'] for k,v in saved.items()}))
    check_manifest(out)
    print(json.dumps(dict(bundle=str(out),manifest_sha256=sha(out/'manifest.json'),files=len(files),
                          bytes=sum(p.stat().st_size for p in out.rglob('*') if p.is_file()),reuse_receipts=saved),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seed-one',choices=['fresh','reuse'],required=True)
    a=p.parse_args(); stage(a.out,a.seed_one)
