"""Exclusive pilot supervisor: no scored IDs, no installs, no implicit BC authorization."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import traceback

import common as c


def isolated_env(out):
    env = os.environ.copy()
    env.pop('PYTHONPATH', None)
    for key, sub in {'XDG_CACHE_HOME':'cache', 'XDG_CONFIG_HOME':'config', 'XDG_DATA_HOME':'data',
                     'XDG_STATE_HOME':'state', 'XDG_RUNTIME_DIR':'runtime', 'TMPDIR':'tmp',
                     'TORCH_HOME':'torch', 'CUDA_CACHE_PATH':'cuda-cache', 'HF_HOME':'hf',
                     'MPLCONFIGDIR':'matplotlib'}.items():
        p = out/sub
        p.mkdir(mode=0o700)
        env[key] = str(p)
    env.update(TMP=env['TMPDIR'], TEMP=env['TMPDIR'], PYTHONDONTWRITEBYTECODE='1',
               PYTHONNOUSERSITE='1', OMP_NUM_THREADS='1', PYTHONUNBUFFERED='1')
    return env


def stop(proc):
    if os.name == 'nt':
        proc.kill()
    else:
        for sig, wait in ((signal.SIGTERM, 5), (signal.SIGKILL, 5)):
            try:
                os.killpg(proc.pid,sig)
            except ProcessLookupError:
                break
            try:
                proc.wait(timeout=wait)
            except subprocess.TimeoutExpired:
                pass
    proc.wait(timeout=5)


def run_child(root, stage, command, deadline, limit=None, launch=None, era_gate=False):
    out = root/stage
    out.mkdir()
    t = time.monotonic()
    remaining = deadline-t
    if remaining <= 0:
        raise TimeoutError('job deadline reached before ' + stage)
    if limit is not None:
        remaining = min(remaining,limit)
    env=isolated_env(out)
    c.dump(out/'invocation.json',dict(argv=command, cwd=str(out), max_seconds=remaining,
           started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
           launch_monotonic=t if launch is None else launch,
           era_gate_deadline_monotonic=deadline if era_gate else None))
    print(f'{stage} => {out}',flush=True)
    with (out/'console.log').open('xb') as log:
        proc=subprocess.Popen(command,cwd=out,env=env,stdout=log,stderr=subprocess.STDOUT,
                              start_new_session=os.name!='nt')
        try:
            rc=proc.wait(timeout=remaining)
        except BaseException:
            stop(proc)
            c.dump(out/'process.json',dict(exit_code=proc.returncode, interrupted=True,
                                           wall_seconds=time.monotonic()-t))
            raise
    c.dump(out/'process.json',dict(exit_code=rc,interrupted=False,wall_seconds=time.monotonic()-t))
    if rc or not (out/'receipt.json').is_file():
        raise RuntimeError(f'{stage}: exit={rc}; missing/invalid completion; see {out}/console.log')
    receipt=c.read(out/'receipt.json')
    for name, digest in receipt.get('artifacts',{}).items():
        if Path(name).name!=name or c.sha(out/name)!=digest:
            raise ValueError(f'{stage}: bad output hash {name}')
    return out,receipt


def member_sha(path):
    return {str(p.relative_to(path)):c.sha(p) for p in sorted(path.iterdir()) if p.is_file()}


def expected_pins():
    paths=[c.HERE/n for n in ('common.py','train.py','pilot.py','validate.py','protocol.json')]
    paths += [c.CODE/'sim_bridge'/n for n in ('episode.py','bridge.py','smoke.py','isaac_worker.py')]
    paths += [c.CODE/'heldout_eval'/n for n in ('controllers.py','harness.py','_archived.py')]
    manifest = c.read(c.HERE/'runtime_pins.json')
    got={p.relative_to(c.CODE).as_posix(): c.sha(p) for p in paths}
    if got != manifest:
        raise ValueError('pilot or bridge source differs from pinned runtime bundle')
    return got


def external_stage(path, stage):
    r=c.read(path/'receipt.json')
    if r['stage']!=stage or r['seed']!=c.PROTOCOL['training_seed'] or r['dataset_sha256']!=c.DEMO_SHA or r['protocol_sha256']!=c.sha(c.HERE/'protocol.json'):
        raise ValueError('external predecessor receipt does not match this protocol')
    if c.read(path/'process.json')['exit_code']!=0:
        raise ValueError('external predecessor did not exit successfully')
    for name,digest in r['artifacts'].items():
        if Path(name).name != name or c.sha(path/name)!=digest:
            raise ValueError('external predecessor artifact mismatch')
    return path,r


def main():
    start=time.monotonic()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['prepare','pretrain-only','bc-train-only','era','bc','bc-practice','both'])
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--run-root',type=Path,required=True)
    p.add_argument('--run-id',required=True)
    p.add_argument('--isaac-python',type=Path)
    p.add_argument('--pretrained',type=Path,help='verified previous pretrain stage directory')
    p.add_argument('--trained-bc',type=Path,help='verified previous BC training stage directory')
    p.add_argument('--era-reference',type=Path,help='paired ERA validation from a previous ERA-only launch')
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    p.add_argument('--approval',type=Path)
    p.add_argument('--max-seconds',type=int,default=c.PROTOCOL['deadline_seconds'])
    a=p.parse_args()
    if not 1<=a.max_seconds<=c.PROTOCOL['deadline_seconds'] or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}',a.run_id):
        p.error('job cap or portable run ID invalid')
    if a.mode in ('pretrain-only','bc-train-only') and a.device!='cpu':
        p.error('standalone training-only stage requires CPU')
    if a.mode in ('era','bc','bc-practice','both') and (sys.platform!='linux' or not a.isaac_python or not a.isaac_python.is_file() or not os.access(a.isaac_python,os.X_OK)):
        p.error('live validation requires the qualified Linux Isaac python.sh')
    if a.mode in ('both','bc','bc-practice','bc-train-only') and not a.approval:
        p.error('BC stage requires explicit author command-contract approval')
    if a.mode=='bc' and not a.era_reference:
        p.error('BC-only continuation requires the completed ERA validation directory')
    if a.mode not in ('bc','bc-practice','both') and a.trained_bc:
        p.error('BC predecessor is only for live BC evaluation')
    if a.mode=='bc-practice' and (not a.trained_bc or a.era_reference):
        p.error('BC practice reuses the trained BC checkpoint and runs one standalone scenario')
    if a.mode not in ('era','both') and a.pretrained:
        p.error('pretraining predecessor is only for ERA/both')
    root=a.run_root.resolve(strict=True)/a.run_id
    root.mkdir()
    era_gate = a.mode == 'era' and 'ERA_PRETRAIN_RECEIPT_SHA256' in os.environ
    if era_gate:
        if not a.pretrained:
            p.error('the bounded ERA launch requires the pinned pretraining input')
        start = float(os.environ['ERA_LAUNCH_MONOTONIC'])
    deadline=start+a.max_seconds
    try:
        for sig in (signal.SIGINT,signal.SIGTERM):
            signal.signal(sig,lambda *_: (_ for _ in ()).throw(InterruptedError('supervisor signaled')))
        source=root/'src'; source.mkdir()
        if a.approval:
            approval = c.approval(a.approval)
            if a.mode=='bc-practice' and approval['bc_contract']!='direct-full-velocity':
                raise ValueError('BC practice requires the approved direct-full-velocity contract')
            pin_at_launch=c.sha(a.approval)
            with (root/'bc_approval.json').open('xb') as f: f.write(a.approval.read_bytes())
            if c.sha(root/'bc_approval.json')!=pin_at_launch: raise ValueError('approval changed during launch')
        pins=expected_pins()
        srcpins=c.stage(a.archive.resolve(strict=True),source)
        c.dump(root/'source_pins.json',srcpins)
        c.dump(root/'manifest.json',dict(unscored=True, mode=a.mode, protocol=c.PROTOCOL,
            protocol_sha256=c.sha(c.HERE/'protocol.json'), runtime_files=pins, cap_seconds=a.max_seconds,
            archive=str(a.archive.resolve()), source_sha256=srcpins,
            bc_approval_sha256=c.sha(root/'bc_approval.json') if a.approval else None))
        summary={}
        runtime=str(a.isaac_python.resolve()) if a.isaac_python else sys.executable
        trainopts=['--source',str(source),'--pins',str(root/'source_pins.json'),'--device',a.device]
        def run(stage, script, args, limit=None):
            return run_child(root, stage, [runtime, '-B', '-u', str(c.HERE/script), *args],
                             deadline, limit, launch=start, era_gate=era_gate and stage=='curriculum')
        def train(stage, options=()):
            path,receipt=run(stage,'train.py',[stage,*trainopts,*options]); summary[stage]=receipt; return path
        def validate(arm, train_path, reference=None):
            options=['--arm',arm,'--source',str(source),'--pins',str(root/'source_pins.json'),'--training',str(train_path)]
            if reference:
                options += ['--reference',str(reference)]
            if arm=='bc':
                options += ['--approval',str(root/'bc_approval.json')]
            path,r=run('validate-'+arm,'validate.py',options,300)
            if not r['nonempty_inference_verified']:
                raise RuntimeError(f'{arm}: no nonempty input; do not score or extend automatically')
            summary['validate-'+arm]=r
            return path
        if a.mode in ('pretrain-only','era','both'):
            if a.pretrained:
                pre,summary['pretrain']=external_stage(a.pretrained.resolve(strict=True),'pretrain')
            else:
                pre=train('pretrain')
        if a.mode in ('era','both'):
            path=train('curriculum',['--predecessor',str(pre)])
            if summary['curriculum']['status'] != 'ESTIMATE_OVER_CAP':
                ref=validate('era',path)
            elif not era_gate or summary['curriculum']['completed_episodes'] != 5:
                raise ValueError('unexpected partial curriculum')
        if a.mode=='bc':
            ref=a.era_reference.resolve(strict=True)
            r=c.read(ref/'receipt.json')
            if (r['arm']!='era_ep100' or r['scenario']!=c.PROTOCOL['scenario'] or not r['nonempty_inference_verified']
                    or r['protocol_sha256']!=c.sha(c.HERE/'protocol.json') or c.read(ref/'process.json')['exit_code']!=0
                    or c.sha(ref/'pre_action.json')!=r['pre_action_sha256']):
                raise ValueError('ERA reference does not match this pilot')
        if a.mode in ('bc','bc-practice','both','bc-train-only'):
            if a.trained_bc:
                path,summary['bc']=external_stage(a.trained_bc.resolve(strict=True),'bc')
            else:
                path=train('bc',['--approval',str(root/'bc_approval.json')])
            if a.mode!='bc-train-only':
                validate('bc', path, None if a.mode=='bc-practice' else ref/'pre_action.json')
        c.verify_stage(source,srcpins)
        expected_pins()
        total_bytes=sum(x.stat().st_size for x in root.rglob('*') if x.is_file())
        status = 'ESTIMATE_OVER_CAP' if summary.get('curriculum', {}).get('status') == 'ESTIMATE_OVER_CAP' else 'PASS'
        c.dump(root/'summary.json',dict(mode=a.mode,status=status,unscored=True,stage_results=summary,
              job_seconds=time.monotonic()-start, produced_file_bytes_before_summary=total_bytes))
    except BaseException as e:
        c.dump(root/'failure.json',dict(type=type(e).__name__, error=str(e), traceback=traceback.format_exc(),
                 elapsed_seconds=time.monotonic()-start))
        raise

if __name__=='__main__':
    main()
