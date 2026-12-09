"""Run only the missing units on a qualified RTX 4090; keep the 5090 D ledger immutable."""
import argparse
import json
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

from continuation_4090 import (ARCHIVE, EXPORT_SHA, FIT_SEEDS, ORIGIN, TARGET_GPU, base, canonical, check, plan, read, sha)

SETUP = Path('/root/autodl-tmp/era-setup-5.1')
ISAAC = SETUP/'isaac-sim-5.1.0/python.sh'
LOCK = SETUP/'validate.lock'
TRANSFER_RESERVE = 11400


def include_last_pair(c, manifest, jobs, original, proof, traces=None):
    pair = [j for j in jobs if j.seed==7263100 and j.scenario==7280032 and j.arm]
    check(len(pair)==2 and pair[1].first==pair[0].key and not pair[0].first, 'last pair differs from original schedule')
    extra = {}
    for j in pair:
        out=proof/j.key
        receipt=out/('receipt.json' if (out/'receipt.json').is_file() else 'receipt_candidate.json')
        r=read(receipt); process=read(out/'process.json')
        check(r['unit']==j.key and read(out/'attempt.json')=={'unit':j.key,'manifest':ORIGIN} and
              process['exit_code']==0 and not process['interrupted'], f'final pair lacks clean original exit: {j.key}')
        names={'attempt.json','process.json','pre_action.json',receipt.name}
        commit=out/'commit.json'
        rh=sha(receipt)
        if commit.exists():
            check(receipt.name=='receipt.json' and read(commit)=={'unit':j.key,'manifest':ORIGIN,'receipt_sha256':rh},
                  'final pair original commit mismatch')
            names.add(commit.name)
        check(r['artifacts']['pre_action.json']==sha(out/'pre_action.json'),'final pair pre-action artifact changed')
        if traces is not None:
            c.verify_files(traces/j.key,r['artifacts'])
        original.valid(j,r,out,receipt)
        extra[j.key]={'receipt_sha256':rh,'commit_sha256':sha(commit) if commit.exists() else None,
                      'trace_sha256':r['artifacts']['trace.jsonl.gz'],'files':c.inventory(out,names)}
    manifest['recovered_original_pair']=extra
    manifest['remaining_units']=[key for key in manifest['remaining_units'] if key not in extra]
    manifest['remaining_flights']-=2
    remaining=[j for j in jobs if j.key in set(manifest['remaining_units'])]
    manifest['measured_mix_seconds']=round(c.predicted(remaining), 3)
    manifest['resume_equivalent_free_disk_bytes']=max(c.UNIT_FREE,int(c.DISK*(.2+.8*len(remaining)/len(jobs))))
    return remaining


def verified_package(c, m, bundle, package, *, seal_with_traces=None):
    source = package/'origin'
    check(sha(source/'EXPORT.json') == EXPORT_SHA, 'export index hash mismatch')
    export = read(source/'EXPORT.json')
    manifest, keep = plan(c,m,export)
    manifest.update(staged_origin_files={**{name:export['files'][name] for name in keep},
                                         'EXPORT.json':sha(source/'EXPORT.json')},
                    source_bundle_manifest_sha256=ORIGIN)
    c.verify_files(source,manifest['staged_origin_files'])
    check(sha(source/'bundle/manifest.json')==ORIGIN, 'archive origin differs from bundle')
    binding = read(source/'run/campaign_start.json')['binding']
    approval = source/'control/approval.json'
    qual = source/'control/qualification.json'
    check(binding=={'sha':ORIGIN,'approval':sha(approval),'qualification':sha(qual)}, 'original runtime binding mismatch')
    jobs = list(c.schedule(m['seeds']))
    check(read(source/'run/ledger.json')=={'manifest':binding,'units':[j.key for j in jobs]}, 'original ledger mismatch')
    original = c.Live(SimpleNamespace(bundle=bundle, approval=approval, qualification=qual), m, read(approval),
                      read(qual), SimpleNamespace(manifest=binding), None, time.time()+120, time.time())
    for j in jobs:
        if j.arm or j.seed not in FIT_SEEDS:
            continue
        ref = manifest['completed_original_units'][j.key]
        out = source/'run/units'/j.key/ref['attempt']
        process = read(out/'process.json')
        check(process['exit_code']==0 and not process['interrupted'], f'original fit did not exit cleanly: {j.key}')
        check(read(out/'attempt.json')=={'unit':j.key,'manifest':ORIGIN} and
              read(out/'commit.json')=={'unit':j.key,'manifest':ORIGIN,'receipt_sha256':ref['receipt_sha256']},
              f'original fit does not match commit: {j.key}')
        receipt = read(out/'receipt.json')
        c.verify_files(out,receipt['artifacts'])
        original.valid(j,receipt,out)
    memo=original.memo.copy()
    pending=include_last_pair(c,manifest,jobs,original,package/'recovered_pair',seal_with_traces)
    check(len(pending)==577 and manifest['remaining_flights']==574, 'recovered campaign denominator differs')
    if seal_with_traces is not None:
        with (package/'carry_forward.json').open('xb') as f: f.write(canonical(manifest))
    else:
        check(read(package/'carry_forward.json')==manifest, 'carry-forward manifest, schedule, or inventory changed')
    return manifest, pending, memo


def control_hashes():
    names = ('continuation_4090.py','run_continuation_4090.py','qualify_continuation_4090.py','launch_continuation_4090.sh')
    return {n:sha(Path(__file__).with_name(n)) for n in names}


def approval_and_qualification(c, a, carry_hash):
    p, q = read(a.approval), read(a.qualification)
    fields = {'decision','author_reference','carry_sha256','qualification_sha256','finish_by','max_elapsed_seconds',
              'transfer_seconds','persistent_run_root','gpu_lock_path'}
    check(set(p)==fields and p['decision']=='APPROVE_4090_CONTINUATION_574_FLIGHTS' and p['author_reference'] and
          p['carry_sha256']==carry_hash and p['qualification_sha256']==sha(a.qualification),
          'explicit author approval for this exact continuation/runtime is required')
    check(type(p['transfer_seconds']) is int and p['transfer_seconds']>=TRANSFER_RESERVE and
          type(p['max_elapsed_seconds']) is int and p['max_elapsed_seconds']>0, 'invalid time/transfer cap')
    check(q.get('schema')==1 and q.get('gpu_name')==TARGET_GPU and q.get('gpu_uuid') and q.get('driver') and
          q.get('isaac_build') and q.get('kit_build') and q.get('carry_sha256')==carry_hash and
          q.get('curriculum_resume')=='stage-start-only' and q.get('qualified_migrated_seeds')==sorted(FIT_SEEDS),
          'missing qualified and manifest-bound RTX 4090 runtime')
    c.verify_files(a.qualification.parent,q['evidence'])
    check(q.get('control_hashes') == control_hashes(), 'continuation source differs from qualification')
    check(set(q['worker_seconds'])=={'medium/era_episode100','medium/bc_direct_epoch10','extreme/era_episode100','extreme/bc_direct_epoch10'} and
          all(type(x) in (int,float) and 0<x<240 for x in q['worker_seconds'].values()), 'invalid measured runtime')
    c.validate_runtime_args(p,q,a)
    check(not a.run.is_relative_to(a.package) and not a.package.is_relative_to(a.run), 'run must be separate from the carried artifacts')
    return p,q


def run(a):
    c,m = base(a.bundle)
    policy,jobs,memo = verified_package(c,m,a.bundle,a.package)
    if a.mode=='inspect':
        print(json.dumps({'archive_sha256':ARCHIVE,'fit_artifacts_verified':len(memo),'remaining_units':len(jobs),
                          'remaining_fit_stages':policy['remaining_fit_stages'],'remaining_flights':policy['remaining_flights'],
                          'early_goal_measured_seconds':c.predicted(jobs),'disk_floor_bytes':policy['resume_equivalent_free_disk_bytes']},indent=2))
        return
    carry_hash=sha(a.package/'carry_forward.json')
    p,q = approval_and_qualification(c,a,carry_hash)
    desc=dict(sha=ORIGIN, carry=carry_hash, approval=sha(a.approval), qualification=sha(a.qualification))
    for s in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP):
        signal.signal(s,c.terminate)
    with c.Lock(a.lock) as fd:
        c.gpu_check(q)
        present=a.run.exists()
        check(not (present and a.mode=='launch') and not (not present and a.mode=='resume'), 'use explicit launch or resume for the current state')
        now=time.time()
        startfile=a.run/'campaign_start.json'
        started=now
        if present:
            check(startfile.is_file(),'missing campaign start; preserve and adjudicate')
            start=read(startfile)
            check(start['binding']==desc and start['started_unix']<=now,'campaign runtime, manifest, approval or clock changed')
            started=start['started_unix']
        stop=min(c.instant(p['finish_by']),started+p['max_elapsed_seconds'])
        predicted=lambda js:sum(q['worker_seconds'][f'{j.difficulty}/{j.arm}'] if j.arm else c.TRAIN_SECONDS[j.stage] for j in js)
        states={'new':len(jobs),'partial':0,'ready':0,'complete':0}
        pending=jobs
        if present:
            check((a.run/'ledger.json').is_file() and (a.run/'units').is_dir(),'missing ledger or units directory; preserve and adjudicate')
            engine=c.Engine(a.run,desc,jobs)
            live=c.Live(a,m,p,q,engine,fd,stop-p['transfer_seconds'],started)
            live.memo.update(memo)
            states=engine.scan()
            pending=[j for j in jobs if engine.state(j)!='complete']
        if pending:
            free=shutil.disk_usage(a.run.parent).free
            hard=c.budget_gate(now=time.time(),stop=stop,predicted=predicted(pending)+1800,transfer=p['transfer_seconds'],
                               free=free,disk=policy['resume_equivalent_free_disk_bytes'] if present else c.DISK)
        else:
            hard=stop
        print(json.dumps(dict(mode=a.mode,**states,estimated_remaining_seconds=predicted(pending),carry_sha256=carry_hash),indent=2),flush=True)
        if a.mode=='preflight':
            return
        if not present:
            a.run.mkdir(mode=0o700)
            c.put(startfile,dict(binding=desc, started_unix=started))
            engine=c.Engine(a.run,desc,jobs)
            live=c.Live(a,m,p,q,engine,fd,hard,started)
            live.memo.update(memo)
        live.deadline=time.monotonic()+hard-time.time()-20
        engine.run(live.worker,resume=a.mode=='resume',validator=live.valid,before=live.before)
        check(engine.scan(live.valid)['complete']==len(jobs),'not all residual units committed')
        done=a.run/'completed.json'
        final=dict(binding=desc,old_flights=1026,new_flights=574,completed_units=len(jobs))
        if not done.exists():
            c.put(done,final)
        else:
            check(read(done)==final,'completion marker mismatch')
        print(f'COMPLETE {a.run}',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('inspect','preflight','launch','resume'))
    p.add_argument('--bundle',required=True,type=Path)
    p.add_argument('--package',required=True,type=Path)
    for name in ('run','approval','qualification'):
        p.add_argument('--'+name,type=Path)
    a=p.parse_args()
    a.bundle=a.bundle.resolve(); a.package=a.package.resolve()
    a.isaac_python=ISAAC; a.cpu_python=ISAAC; a.lock=LOCK
    if a.mode!='inspect' and any(getattr(a,k) is None for k in ('run','approval','qualification')):
        p.error('this mode requires --run, --approval, and --qualification')
    try:
        run(a)
    except (OSError, ValueError, TimeoutError, InterruptedError, subprocess.TimeoutExpired) as exc:
        print(f'STOP: {exc}',file=sys.stderr)
        raise SystemExit(2)

if __name__=='__main__':
    main()




