"""Fail-closed, sequential campaign control plane. Does not import Torch or Isaac."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import signal
import subprocess
import sys
import time
import uuid

SEEDS = [7260100, 7261100, 7262100, 7263100, 7264100]
PANEL = {d: list(range(s, s+80)) for d, s in (('medium', 7280000), ('extreme', 9280000))}
ARMS = ('era_episode100', 'bc_direct_epoch10')
STAGES = ('pretrain', 'curriculum', 'bc')
POLICY = {'archive_sha256': '92ecdfc4c6155ddf6defa5ef801ef273b800347fa5a24d754167389813641b10',
          'demo_sha256': '03fed5f0c340fefb67d51fc767811d978831da1665a182f4fb579e7ff09c64be',
          'source_protocol_sha256': '1c87316bdb41007dfb8eda6f6b204c3a3a2140ed91236d8a60241fe0e01fb714',
          'horizon': 2000, 'curriculum_episodes': 100, 'epochs': 10,
          'bc_contract': 'direct-full-velocity', 'gpu': 'NVIDIA GeForce RTX 5090 D'}
DISK = 24 * 1024**3
UNIT_FREE = 2 * 1024**3
TRANSFER = 11400
TRAIN_SECONDS = {'pretrain': 138, 'curriculum': 718, 'bc': 87}
EVAL_SECONDS = {('medium', ARMS[0]): 32.061, ('medium', ARMS[1]): 52.744,
                ('extreme', ARMS[0]): 35.770, ('extreme', ARMS[1]): 70.068}
CAP = {'pretrain': 1200, 'curriculum': 7200, 'bc': 900, 'flight': 240}


class Refusal(ValueError):
    pass


def need(ok, msg):
    if not ok:
        raise Refusal(msg)


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def canonical(x):
    return (json.dumps(x, sort_keys=True, indent=2, allow_nan=False)+'\n').encode()


def syncdir(p):
    if os.name != 'nt':
        fd = os.open(p, os.O_RDONLY | os.O_DIRECTORY)
        try: os.fsync(fd)
        finally: os.close(fd)


def put(p, data):
    """Write atomically and never replace the destination (same-volume hard link)."""
    p = Path(p)
    tmp = p.parent/f'.pending-{p.name}-{uuid.uuid4().hex}'
    with tmp.open('xb') as f:
        f.write(canonical(data)); f.flush(); os.fsync(f.fileno())
    os.link(tmp, p)
    syncdir(p.parent)
    tmp.unlink()


def safe_rel(name):
    p = PurePosixPath(name)
    need(p.parts and not p.is_absolute() and '\\' not in name and '..' not in p.parts and p.as_posix() == name,
         f'unsafe path {name}')
    return p


def artifact(root, name):
    p = root/safe_rel(name)
    need(p.is_file() and not p.is_symlink() and p.resolve() == root.resolve()/safe_rel(name), f'missing or aliased file {p}')
    return p


def inventory(root, names):
    return {n: sha(artifact(root,n)) for n in sorted(names)}


def verify_files(root, files):
    need(isinstance(files,dict) and files, 'empty or invalid inventory')
    for name,digest in files.items():
        need(sha(artifact(root,name)) == digest, f'hash mismatch: {root/name}')


def verify_bundle(root, files):
    nodes = list(root.rglob('*'))
    need(not any(p.is_symlink() for p in nodes), 'aliased bundle member')
    actual = {p.relative_to(root).as_posix() for p in nodes if p.is_file()}
    need(actual == set(files)|{'manifest.json'}, 'bundle inventory differs from staged files')
    verify_files(root,files)


@dataclass(frozen=True)
class Unit:
    seed: int
    stage: str
    difficulty: str | None = None
    scenario: int | None = None
    arm: str | None = None
    first: str | None = None

    @property
    def key(self):
        identity = [str(self.seed), self.stage] if not self.arm else [str(self.seed),self.difficulty,str(self.scenario),self.arm]
        return '-'.join(identity)


def schedule(seeds):
    for j,seed in enumerate(seeds):
        for stage in STAGES:
            yield Unit(seed,stage)
        for d,ids in PANEL.items():
            for i,s in enumerate(ids):
                a,b = ARMS if (i+j)%2 == 0 else ARMS[::-1]
                first = Unit(seed,'flight',d,s,a)
                yield first
                yield Unit(seed,'flight',d,s,b,first.key)


class Lock:
    """Real flock(2) on Linux, Windows byte lock for laptop dry-run fixtures."""
    def __init__(self,p): self.path = Path(p)
    def __enter__(self):
        need(self.path.is_file() and self.path.resolve()==self.path and not self.path.is_symlink(), 'lock absent or aliased')
        self.f = self.path.open('r+b', buffering=0)
        try:
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(self.f.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(self.f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as e:
            self.f.close()
            raise Refusal('shared GPU lock busy') from e
        return self.f.fileno()
    def __exit__(self,*_):
        # The inherited open file description remains locked if a worker outlives us.
        self.f.close()


def promote_candidate(out, unit, manifest, validator):
    candidate=artifact(out,'receipt_candidate.json')
    process=read(artifact(out,'process.json'))
    need(process['exit_code']==0 and not process['interrupted'],'candidate lacks a clean worker exit')
    receipt=read(candidate)
    need(receipt['unit']==unit.key and receipt['manifest']==manifest,'candidate binding differs')
    verify_files(out,receipt['artifacts'])
    validator(unit,receipt,out,candidate)
    put(out/'receipt.json',receipt)


class Engine:
    """Append-only attempt directories; a worker publishes its receipt after cleanup."""
    def __init__(self,root,manifest,jobs):
        self.root = root.resolve()
        self.manifest = manifest
        self.jobs = list(jobs)
        self.units = self.root/'units'
        self.keys = {j.key for j in self.jobs}
        need(len(self.keys)==len(self.jobs),'duplicate unit in schedule')
        self.units.mkdir(exist_ok=True)
        need(self.units.resolve()==self.units,'aliased units directory')
        plan = self.root/'ledger.json'
        value = dict(manifest=manifest, units=[j.key for j in self.jobs])
        if not plan.exists(): put(plan,value)
        else: need(read(plan)==value,'manifest or schedule differs from existing ledger')

    def attempts(self,j):
        p = self.units/j.key
        if not p.exists(): return []
        need(p.is_dir() and not p.is_symlink(),f'aliased unit {j.key}')
        dirs=sorted(p.iterdir())
        for i,d in enumerate(dirs,1):
            need(d.is_dir() and not d.is_symlink() and d.name==f'attempt-{i:04d}',f'unknown attempt {d}')
        return dirs

    def path(self,j): return self.attempts(j)[-1]

    def reserve(self,j):
        p=self.units/j.key
        p.mkdir(exist_ok=True)
        out=p/f'attempt-{len(self.attempts(j))+1:04d}'
        out.mkdir(); syncdir(p); syncdir(self.units)
        put(out/'attempt.json',dict(unit=j.key, manifest=self.manifest['sha']))
        return out

    def state(self,j,validator=None):
        attempts=self.attempts(j)
        if not attempts: return 'new'
        valid=[d for d in attempts if (d/'receipt.json').exists()]
        need(len(valid)<=1,f'duplicate completion {j.key}')
        if not valid:
            out=attempts[-1]
            p=out/'process.json'
            if p.exists() and not read(p).get('interrupted'):
                if not ((out/'receipt_candidate.json').is_file() and read(p).get('exit_code')==0):
                    raise Refusal(f'failed attempt requires adjudication: {j.key}')
                if validator is None:
                    return 'ready'
                promote_candidate(out,j,self.manifest['sha'],validator)
                valid=[out]
            else:
                return 'partial'
        out=valid[0]
        need(out==attempts[-1],f'attempt after completion {j.key}')
        attempt=read(out/'attempt.json')
        need(attempt==dict(unit=j.key,manifest=self.manifest['sha']),f'wrong attempt identity {j.key}')
        r = read(out/'receipt.json')
        need(r['unit']==j.key,f'wrong receipt identity {j.key}')
        if (out/'process.json').exists():
            p=read(out/'process.json')
            need(p['interrupted'] or p['exit_code']==0,f'failed process with receipt {j.key}; adjudicate')
        verify_files(out,r['artifacts'])
        if validator: validator(j,r,out)
        recorded=dict(unit=j.key,manifest=self.manifest['sha'],receipt_sha256=sha(out/'receipt.json'))
        commit=out/'commit.json'
        if commit.exists(): need(read(commit)==recorded,f'commit mismatch {j.key}')
        return 'complete' if commit.exists() else 'ready'

    def scan(self,validator=None):
        need(all(p.is_dir() and p.name in self.keys for p in self.units.iterdir()),'unknown ledger unit')
        counts=dict(new=0,partial=0,ready=0,complete=0)
        hole=False
        for j in self.jobs:
            s=self.state(j,validator)
            need(not hole or s=='new',f'out-of-order existing unit {j.key}')
            hole=hole or s in ('new','partial','ready')
            counts[s]+=1
        return counts

    def run(self,worker,*,limit=None,resume=False,validator=None,before=None):
        self.scan(validator)
        for i,j in enumerate(self.jobs):
            s=self.state(j,validator)
            if s=='complete': continue
            if s!='ready':
                need(s!='partial' or resume,f'partial attempt {j.key}; use explicit resume')
                if limit is not None and limit<=0: return
                if before: before(j)
                out=self.reserve(j)
                worker(j,out)
                need(self.state(j,validator)=='ready',f'no verified worker receipt {j.key}')
                if limit is not None: limit-=1
            out=self.path(j)
            put(out/'commit.json',dict(unit=j.key,manifest=self.manifest['sha'],receipt_sha256=sha(out/'receipt.json')))


def budget_gate(*,now,stop,predicted,transfer,free,disk):
    need(stop-now>=predicted+transfer,'deadline cannot cover estimated remaining work and transfer reserve')
    need(free>=disk,'insufficient disk for remaining campaign')
    return stop-transfer


def instant(x):
    t=datetime.fromisoformat(x)
    need(t.utcoffset() is not None,'deadline requires explicit UTC offset')
    return t.timestamp()


def approved(bundle, manifest, approval_path, qualification_path):
    need(approval_path.is_file() and qualification_path.is_file(),'explicit author approval and runtime qualification are required')
    a=read(approval_path); q=read(qualification_path); digest=sha(bundle/'manifest.json')
    exact={'schema','decision','author_reference','manifest_sha256','qualification_sha256','finish_by','max_elapsed_seconds',
           'transfer_seconds','seed_one_eligibility','persistent_run_root','gpu_lock_path'}
    need(set(a)==exact and a['schema']==1 and a['decision']=='APPROVE_TRAINING_AND_1600_SCORED_FLIGHTS'
         and isinstance(a['author_reference'],str) and a['author_reference'].strip()
         and a['manifest_sha256']==digest and a['qualification_sha256']==sha(qualification_path),'explicit matching author approval required')
    need(type(a['max_elapsed_seconds']) is int and a['max_elapsed_seconds']>0 and
         type(a['transfer_seconds']) is int and a['transfer_seconds']>=TRANSFER,'invalid elapsed or evidence budget')
    instant(a['finish_by'])
    need(q.get('schema')==1 and q.get('approved_runtime_reference') and q.get('manifest_sha256')==digest and
          q.get('gpu_name')==POLICY['gpu'] and q.get('gpu_uuid') and q.get('driver') and q.get('isaac_build') and q.get('kit_build') and
         all(set(q.get(k,{}))=={'torch','numpy','python','cuda_build'} for k in ('cpu','isaac')) and
         all(re.fullmatch(r'[0-9a-f]{64}',q.get(k,'')) for k in ('isaac_python_sha256','cpu_python_sha256','isaac_version_file_sha256','isaac_engine_sha256')),
         'missing manifest-bound target runtime qualification')
    need(q.get('curriculum_resume') in ('stage-start-only','qualified-episode-boundary'),'missing curriculum continuation policy')
    # No episode-boundary continuation of native Isaac state has been qualified for this implementation.
    need(q['curriculum_resume']=='stage-start-only','episode-boundary curriculum resume is not qualified in this implementation')
    if manifest['seed_one']=='reuse':
        eligibility=a['seed_one_eligibility']
        need(isinstance(eligibility,dict) and set(eligibility)=={'prospective_reference','same_recipe','no_outcome_selection','pilot_receipts_sha256','cpu_runtime_equivalence_reference'}
            and eligibility['prospective_reference'] and eligibility['same_recipe'] is True and eligibility['no_outcome_selection'] is True and
            eligibility['pilot_receipts_sha256']==manifest['reuse_receipts'],'seed one lacks prospective, hash-bound eligibility')
        for stage in STAGES:
            r=read(bundle/'reuse'/stage/'receipt.json'); profile=q['isaac' if stage=='curriculum' else 'cpu']
            same=all(r['runtime'].get(k)==v for k,v in profile.items())
            if stage=='curriculum':
                need(same and r['runtime']['kit_build']==q['kit_build'],'pilot ERA curriculum runtime differs')
            else:
                need(same or (isinstance(eligibility['cpu_runtime_equivalence_reference'],str) and
                     eligibility['cpu_runtime_equivalence_reference'].strip()),
                     'seed one CPU runtime differs; prospective equivalence approval is required')
    else:
        need(a['seed_one_eligibility'] is None,'fresh route must not approve reuse')
    return a,q


def check_manifest(bundle):
    manifest=read(bundle/'manifest.json')
    need(manifest['schema']==1 and manifest['policy']==POLICY and manifest['seed_one'] in ('reuse','fresh'),'bad protocol manifest')
    expected=SEEDS if manifest['seed_one']=='reuse' else [7265100,*SEEDS[1:]]
    need(manifest['seeds']==expected,'invalid training seed plan')
    verify_bundle(bundle,manifest['files'])
    p=bundle/'schedule.csv'
    with p.open(newline='') as f:
        actual=[(int(r['seed']),r['difficulty'],int(r['scenario']),r['arm']) for r in csv.DictReader(f)]
    need(actual==[(j.seed,j.difficulty,j.scenario,j.arm) for j in schedule(expected) if j.arm], 'duplicate or mismatched evaluation schedule')
    return manifest


def predicted(jobs):
    return sum(EVAL_SECONDS[(j.difficulty,j.arm)] if j.arm else TRAIN_SECONDS[j.stage] for j in jobs)


def gpu_check(q):
    args=['nvidia-smi','--query-gpu=name,uuid,driver_version','--format=csv,noheader,nounits']
    observed=subprocess.check_output(args,text=True).strip()
    need([s.strip() for s in observed.split(',')]==[q['gpu_name'],q['gpu_uuid'],q['driver']],
         'wrong GPU identity or driver')
    used=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
    need(not used,'GPU has existing compute processes')


def fit_record(p,stage,seed,protocol_sha):
    files={'pretrain':{'agent_pretrained.pt'},'curriculum':{'agent_finetuned_99.pt','knowledge_bank_snapshot_99.pt'},'bc':{'bc_policy.pt'}}[stage]
    need(p['stage']==stage and p['seed']==seed and p['dataset_sha256']==POLICY['demo_sha256'] and
         p['protocol_sha256']==protocol_sha and set(p['artifacts'])==files,'wrong fit recipe, seed or output set')
    if stage=='curriculum':
        need(p['completed_episodes']==100 and p['final_episode_index']==99 and p['status']=='COMPLETE' and
             p['initial_bank_rows']==27075,'incomplete curriculum checkpoint pair')
    else:
        kind='encoder' if stage=='pretrain' else 'tensor'
        need(p['epochs']==10 and p['count']==27075 and p[f'initial_{kind}_sha256']!=p[f'final_{kind}_sha256'],'incomplete or nonfresh fit')
        if stage=='bc': need(p['bc_contract']==POLICY['bc_contract'],'wrong BC-IL command contract')


def reused(bundle,manifest,stage):
    d=bundle/'reuse'/stage
    name='receipt.json'
    r=read(d/name)
    fit_record(r,stage,SEEDS[0],POLICY['source_protocol_sha256'])
    verify_files(d,r['artifacts'])
    need(sha(d/name)==manifest['reuse_receipts'][stage],'reused receipt changed')
    process=read(d/'process.json')
    need(process['exit_code']==0 and not process['interrupted'],'unclean reused fit')
    return dict(out=str(d),model_hashes=r['artifacts'],receipt_name=name,receipt_sha256=sha(d/name))


def validate_runtime_args(approval,q,args):
    need(sys.platform=='linux','live launch requires Linux; use dry-run on the laptop')
    root=args.run
    need(root.is_absolute() and root.resolve()==root and root.parent.is_dir() and
         root==Path(approval['persistent_run_root']) and root.is_relative_to('/root/autodl-tmp') and
         not root.is_relative_to(args.bundle) and not args.bundle.is_relative_to(root),'run must be approved and on the persistent data disk, outside the bundle')
    need(root.parent.stat().st_dev==Path('/root/autodl-tmp').stat().st_dev and
         (not root.exists() or root.stat().st_dev==root.parent.stat().st_dev),'run paths differ from persistent data volume')
    need(args.lock==Path(approval['gpu_lock_path'])==Path('/root/autodl-tmp/era-setup-5.1/validate.lock'),'use the qualified shared GPU lock')
    for path,k in ((args.isaac_python,'isaac_python_sha256'),(args.cpu_python,'cpu_python_sha256')):
        need(path.is_absolute() and path.is_file() and os.access(path,os.X_OK) and sha(path)==q[k],'interpreter executable mismatches qualification')
    version=Path(q.get('isaac_version_file',''))
    need(version.is_absolute() and version.is_file() and version.resolve().is_relative_to(args.isaac_python.parent.resolve()) and
         sha(version)==q['isaac_version_file_sha256'],'Isaac release marker mismatches qualification')
    need(shutil.which('timeout') and shutil.which('nvidia-smi'),'missing Linux process/GPU utilities')
    need(q.get('isaac_engine_sha256') and sha(args.isaac_python.parent/'kit/python/bin/python3')==q['isaac_engine_sha256'],
         'embedded Isaac Python executable differs from qualification')


class Live:
    def __init__(self,args,m,a,q,engine,fd,hard_wall,started):
        self.args,self.m,self.a,self.q,self.e,self.fd=args,m,a,q,engine,fd
        self.approval_hash=sha(args.approval); self.qual_hash=sha(args.qualification)
        self.memo={}
        self.deadline=time.monotonic()+hard_wall-time.time()-20  # process-group cleanup reserve
        self.started=started

    def recipe_inputs(self,seed):
        recipe=read(self.args.bundle/'code/training_repeat_pilot/protocol.json')
        recipe.update(training_seed=seed,era_curriculum_first_seed=seed)
        proto_hash=hashlib.sha256(canonical(recipe)).hexdigest()
        approval=dict(bc_contract=POLICY['bc_contract'], protocol_sha256=proto_hash,
                      authorization_reference=f'campaign author approval SHA-256 {self.approval_hash}')
        return recipe,approval,proto_hash

    def recipe(self,seed):
        r,ap,digest=self.recipe_inputs(seed)
        parent=self.e.root/'recipes'; parent.mkdir(exist_ok=True)
        path=parent/str(seed);path.mkdir(exist_ok=True)
        need(path.resolve()==path,'recipe directory alias')
        for filename,value in (('protocol.json',r),('bc_approval.json',ap)):
            p=path/filename
            if not p.exists(): put(p,value)
            need(p.read_bytes()==canonical(value),'recipe bytes mismatch')
        return path,digest

    def deps(self,j):
        keys={'pretrain':(), 'bc':(), 'curriculum':('pretrain',),
              'flight':('curriculum','bc')}[j.stage]
        try: train={k:self.memo[f'{j.seed}-{k}'] for k in keys}
        except KeyError as e: raise Refusal(f'missing completed training dependency {e}') from e
        other=self.memo.get(j.first)
        need(not j.first or other is not None,'missing completed paired flight')
        return train,other

    def input_hashes(self,j):
        train,other=self.deps(j)
        return {**{k:v['receipt_sha256'] for k,v in train.items()},
                **({'paired_first':other['receipt_sha256']} if other else {})}

    def valid(self,j,r,p,receipt_path=None):
        _,ap,digest=self.recipe_inputs(j.seed)
        need((r['manifest'],r['qualification'],r['recipe'],r['input_hashes'])==
             (self.e.manifest['sha'],self.qual_hash,digest,self.input_hashes(j)), 'worker receipt has mismatched binding')
        source=Path(p)
        h=sha(receipt_path or source/'receipt.json')
        if j.stage!='flight':
            t=r['training']; need(t==read(source/'pilot_receipt.json'),'training metadata mismatch')
            expected=set(t['artifacts'])|{'pilot_receipt.json', 'progress.jsonl' if j.stage=='curriculum' else 'fresh_initialization.json'}
            need(set(r['artifacts'])==expected and all(r['artifacts'][n]==v for n,v in t['artifacts'].items()),'incomplete training artifact pair')
            fit_record(t,j.stage,j.seed,digest)
            need(r['checkpoint_step']==(100 if j.stage=='curriculum' else 10),'training boundary incomplete')
            q_profile=self.q['isaac' if j.stage=='curriculum' else 'cpu']
            need(all(t['runtime'].get(k)==v for k,v in q_profile.items()),'training record has wrong runtime')
            if j.stage=='curriculum':
                rows=[json.loads(s) for s in (source/'progress.jsonl').read_text().splitlines()]
                need([z['episode_seed_argument'] for z in rows]==list(range(j.seed,j.seed+100)) and
                     t['runtime']['kit_build']==self.q['kit_build'] and
                     t['pretrained_sha256']==self.memo[f'{j.seed}-pretrain']['model_hashes']['agent_pretrained.pt'],
                     'curriculum lineage differs from approved seed or runtime')
            else:
                fresh=read(source/'fresh_initialization.json');kind='encoder' if j.stage=='pretrain' else 'tensor'
                key='encoder_tensor_sha256' if j.stage=='pretrain' else 'initial_tensor_sha256'
                need(fresh['predecessor_checkpoint'] is None and fresh.get('training_seed',fresh.get('seed'))==j.seed and
                     fresh[key]==t[f'initial_{kind}_sha256'],'initialization receipt mismatch')
                if j.stage=='bc': need(t['approval_sha256']==hashlib.sha256(canonical(ap)).hexdigest(),'wrong BC fit approval')
            self.memo[j.key]=dict(out=str(source),model_hashes=t['artifacts'],receipt_name='pilot_receipt.json',receipt_sha256=h)
            return
        f=r['flight']; train,other=self.deps(j); arm='curriculum' if j.arm==ARMS[0] else 'bc'
        need(f['model_hashes']==train[arm]['model_hashes'] and set(r['artifacts'])=={'trace.jsonl.gz','pre_action.json'},'wrong flight artifact set')
        need(1<=f['steps']<=f['horizon']==2000 and (f['termination']=='goal_reached' or f['termination']=='horizon' and f['steps']==2000)
             and 0<=f['decisions']<=f['steps'] and 0<=f['warnings']+f['collisions']<=f['steps'], 'invalid flight counts or termination')
        d,w,c=(f[k] for k in ('decisions','warnings','collisions'))
        need(f['dense_safe_progress']==(d-w-c)/max(d,1) and f['actuator']['physics_step_delta_every_frame']==1 and
             f['actuator']['max_per_axis_readback_error_mps']<=1e-5 and f['actuator']['nonempty']==d and
             f['replay']['nonempty_observation_inference_verified']==bool(d) and f['trace_sha256']==f['replay']['trace_sha256'],
             'invalid replay/actuator evidence')
        need(f['runtime']=={k:self.q[k] for k in ('kit_build','isaac_build')} and f['pre_action']==read(source/'pre_action.json')['digests'],
             'runtime or pre-action evidence does not match')
        if other:
            need(f['pre_action']==other['digests'] and f['reference_receipt']==other['receipt_sha256'] and
                 type(f['shared_draws']) is int and f['shared_draws']>=0,'paired scene/shared draws not verified')
        else: need(f['reference_receipt'] is None and f['shared_draws'] is None,'unexpected first-arm reference')
        self.memo[j.key]=dict(out=str(source),files=r['artifacts'],digests=f['pre_action'],receipt_sha256=h)

    def populate_reuse(self):
        if self.m['seed_one']=='reuse':
            for s in STAGES: self.memo[f'{SEEDS[0]}-{s}']=reused(self.args.bundle,self.m,s)
            r=read(self.args.bundle/'reuse/curriculum/receipt.json')
            need(r['pretrained_sha256']==self.memo[f'{SEEDS[0]}-pretrain']['model_hashes']['agent_pretrained.pt'],'wrong reused encoder ancestry')

    def before(self,j):
        if j.stage=='curriculum':
            for old in self.e.attempts(j):
                need(not (old/'pilot_receipt.json').exists() and not (old/'episode-checkpoints/step-0100.json').exists(),
                     'curriculum reached its final boundary without a sealed receipt; preserve and adjudicate, do not retrain')
        need(self.deadline-time.monotonic() >= (EVAL_SECONDS[(j.difficulty,j.arm)] if j.arm else TRAIN_SECONDS[j.stage]),
             'hard deadline: not enough time to start next unit')
        need(shutil.disk_usage(self.e.root).free >= UNIT_FREE,'persistent disk below per-unit hard floor')
        if j.stage in ('flight','curriculum'): gpu_check(self.q)

    def worker(self,j,out):
        from dataclasses import asdict
        recipe,digest=self.recipe(j.seed)
        train,other=self.deps(j)
        spec=dict(unit=asdict(j),manifest=self.e.manifest['sha'],source=str(self.args.bundle/'source'),
                  qualification=self.qual_hash,runtime=self.q,recipe=digest,recipe_dir=str(recipe),
                  train=train,reference=other,input_hashes=self.input_hashes(j),lock=str(self.args.lock))
        put(out/'job.json',spec)
        path=self.args.bundle/'code/five_seed_campaign/worker.py'
        py=self.args.isaac_python if j.stage in ('curriculum','flight') else self.args.cpu_python
        allowance=min(CAP[j.stage],int(self.deadline-time.monotonic()))
        need(allowance>0,'deadline reached before spawning')
        # Native timeout still enforces the unit deadline if the parent dies abruptly.
        argv=['timeout','--kill-after=8s',str(allowance)+'s',str(py),'-B','-u',str(path),'--job',str(out/'job.json')]
        env=dict(os.environ)
        for key in ('PYTHONPATH','PYTHONHOME','PYTHONEXE','ERA_PRETRAIN_RECEIPT_SHA256'): env.pop(key,None)
        env.update(ERA_CAMPAIGN_LOCK_FD=str(self.fd), PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1')
        temp=out/'runtime';temp.mkdir()
        for key in ('TMPDIR','XDG_CACHE_HOME','XDG_CONFIG_HOME','XDG_DATA_HOME','XDG_STATE_HOME','XDG_RUNTIME_DIR','CUDA_CACHE_PATH','TORCH_HOME'):
            p=temp/key;p.mkdir(mode=0o700);env[key]=str(p)
        start=time.monotonic()
        put(out/'invocation.json',dict(argv=argv,max_seconds=allowance,launch_monotonic=start,
                                       era_gate_deadline_monotonic=None,unit=j.key))
        need(time.monotonic()+allowance<=self.deadline+1,'deadline shrank during scratch preparation')
        print(f'START {j.key} {out}',flush=True)
        with (out/'console.log').open('xb') as log:
            proc=subprocess.Popen(argv,cwd=out,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(self.fd,))
            try:
                rc=proc.wait(timeout=allowance+9)
            except BaseException:
                stop_group(proc)
                put(out/'process.json',dict(exit_code=proc.returncode,interrupted=True,wall_seconds=time.monotonic()-start))
                raise
        put(out/'process.json',dict(exit_code=rc,interrupted=rc in (124,137) and time.monotonic()-start>=allowance-1,wall_seconds=time.monotonic()-start))
        need(rc==0 and (out/'receipt_candidate.json').is_file(),f'failed worker {j.key}; inspect {out}/console.log')
        promote_candidate(out,j,self.e.manifest['sha'],self.valid)
        for name in ('runtime','kit'):
            scratch=out/name
            if scratch.exists():
                need(scratch.is_dir() and not scratch.is_symlink() and scratch.resolve()==scratch,
                     f'refuse to remove aliased scratch: {scratch}')
                shutil.rmtree(scratch)  # only scratch belonging to a sealed successful attempt


def stop_group(proc):
    for sig in (signal.SIGTERM,signal.SIGKILL):
        try: os.killpg(proc.pid,sig)
        except ProcessLookupError: break
        try: proc.wait(timeout=5)
        except subprocess.TimeoutExpired: pass
    proc.wait(timeout=5)


def terminate(*_):
    raise InterruptedError('campaign supervisor interrupted; partial attempt preserved')


def args_for_run(a):
    for x in ('approval','qualification','isaac_python','cpu_python','lock','run'):
        need(getattr(a,x) is not None,f'--{x.replace("_","-")} is required')


def live(a,m,jobs):
    args_for_run(a)
    ap,q=approved(a.bundle,m,a.approval,a.qualification)
    validate_runtime_args(ap,q,a)
    signals=(signal.SIGTERM,signal.SIGINT,signal.SIGHUP)
    for sig in signals: signal.signal(sig,terminate)
    desc=dict(sha=sha(a.bundle/'manifest.json'),approval=sha(a.approval),qualification=sha(a.qualification))
    with Lock(a.lock) as fd:
        gpu_check(q)
        existing=a.run.is_dir()
        need(existing or a.mode!='resume','cannot resume a nonexistent run')
        need(not existing or a.mode!='launch','run exists; use status then explicit resume')
        ledger=a.run/'campaign_start.json'
        now=time.time()
        if existing:
            b=read(ledger); need(b['binding']==desc,'run originally launched with a different manifest/approval/runtime')
            started=b['started_unix']
            need(now>=started,'clock predates campaign start; refuse')
        else: started=a.entry_wall
        cutoff=min(instant(ap['finish_by']),started+ap['max_elapsed_seconds'])
        free=shutil.disk_usage(a.run if existing else a.run.parent).free
        if existing:
            e=Engine(a.run,desc,jobs)
            l=Live(a,m,ap,q,e,fd,cutoff-ap['transfer_seconds'],started);l.populate_reuse()
            states=e.scan(l.valid)
            remaining=[j for j in jobs if j.key not in l.memo]
            if remaining:
                # Reserve a prorated conservative volume plus scratch. No fs mutation on a refusal.
                disk=max(UNIT_FREE, int(DISK*(.2+.8*len(remaining)/len(jobs))))
                hard=budget_gate(now=time.time(),stop=cutoff,predicted=predicted(remaining)+120,transfer=ap['transfer_seconds'],free=free,disk=disk)
                l.deadline=time.monotonic()+hard-time.time()-20
        else:
            hard=budget_gate(now=time.time(),stop=cutoff,predicted=predicted(jobs)+1800,transfer=ap['transfer_seconds'],free=free,disk=DISK)
            remaining=jobs; states=dict(new=len(jobs),partial=0,ready=0,complete=0)
        print(json.dumps(dict(mode=a.mode,**states,estimated_remaining_seconds=predicted(remaining),
                              transfer_seconds=ap['transfer_seconds'],disk_free_bytes=free),indent=2),flush=True)
        if a.mode=='preflight': return
        if not existing:
            a.run.mkdir(mode=0o700)
            put(ledger,dict(binding=desc,started_unix=started))
            e=Engine(a.run,desc,jobs)
            l=Live(a,m,ap,q,e,fd,hard,started);l.populate_reuse()
        e.run(l.worker,resume=a.mode=='resume',validator=l.valid,before=l.before)
        complete=a.run/'completed.json'
        final=dict(binding=desc, scored_flights=sum(bool(j.arm) for j in jobs),verify=e.scan(l.valid))
        if not complete.exists(): put(complete,final)
        else: need(read(complete)==final,'completion marker mismatch')
        print(f'COMPLETE {a.run}',flush=True)


def status(a):
    need(a.run is not None and a.run.is_dir() and (a.run/'ledger.json').is_file(),'campaign has no ledger')
    ledger=read(a.run/'ledger.json'); binding=read(a.run/'campaign_start.json')['binding']
    m=read(a.bundle/'manifest.json')
    jobs=[j for j in schedule(m['seeds']) if not (m['seed_one']=='reuse' and j.seed==SEEDS[0] and not j.arm)]
    need(binding['sha']==sha(a.bundle/'manifest.json'),'status bundle differs from campaign')
    e=Engine(a.run,binding,jobs)
    need(ledger==read(a.run/'ledger.json'),'ledger changed during status')
    print(json.dumps(e.scan(),indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['dry-run','preflight','launch','status','resume'])
    for name in ('bundle','run','approval','qualification','isaac-python','cpu-python','lock'):
        p.add_argument('--'+name,type=Path,required=name=='bundle')
    entry=time.time(); a=p.parse_args(); a.bundle=a.bundle.resolve(); a.entry_wall=entry
    if a.mode=='status': status(a);return
    m=check_manifest(a.bundle)
    jobs=[j for j in schedule(m['seeds']) if not (m['seed_one']=='reuse' and j.seed==SEEDS[0] and not j.arm)]
    if a.mode=='dry-run':
        print(json.dumps(dict(mode='draft only; no worker or GPU invoked',manifest_sha256=sha(a.bundle/'manifest.json'),
                              seed_one=m['seed_one'], training_units=sum(not j.arm for j in jobs),evaluation_units=sum(bool(j.arm) for j in jobs),
                              observed_mix_work_seconds=predicted(jobs),transfer_reserve_seconds=TRANSFER,initial_free_disk_floor_bytes=DISK),indent=2))
        return
    live(a,m,jobs)


if __name__=='__main__':
    try: main()
    except (Refusal,TimeoutError,InterruptedError,subprocess.TimeoutExpired) as e:
        print(f'STOP: {e}',file=sys.stderr)
        sys.exit(2)
