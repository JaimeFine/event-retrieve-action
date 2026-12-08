"""Internal worker. Its completion receipt is published only after runtime teardown."""
import argparse
import gzip
import json
import os
from pathlib import Path
import shutil
import sys
import time

from campaign import (ARMS, POLICY, Unit, artifact, inventory, need, put, read, schedule, sha, verify_files)
from checkpoints import Checkpoints
from training import bc_hook, curriculum_hook, encoder_hook

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'training_repeat_pilot'))
import common as c
import train
from validate import actuator_audit, controlled_replay, make_controller, pilot_execute


def runtime_profile():
    import numpy
    import torch
    return dict(torch=torch.__version__,numpy=numpy.__version__,python=sys.version,cuda_build=torch.version.cuda)


def isaac_identity(q):
    import omni.kit.app
    kit=omni.kit.app.get_app().get_build_version()
    need(kit==q['kit_build'] and sha(Path(q['isaac_version_file']))==q['isaac_version_file_sha256'],
         'Isaac/Kit identity differs from qualification')
    return dict(kit_build=kit,isaac_build=q['isaac_build'])


def stage_predecessor(data,out):
    d=out/'predecessor'; d.mkdir()
    inp=Path(data['out'])
    for source,name in ((data['receipt_name'],'receipt.json'),('agent_pretrained.pt','agent_pretrained.pt'),
                        ('fresh_initialization.json','fresh_initialization.json')):
        os.link(artifact(inp,source),d/name)
    put(d/'process.json',dict(exit_code=0,interrupted=False,source='validated sealed predecessor',receipt_sha256=sha(d/'receipt.json')))
    return d


def fit(spec,out,unit,q,publish):
    stage=unit.stage
    src=Path(spec['source'])
    c.HERE=Path(spec['recipe_dir'])
    c.PROTOCOL=c.read(c.HERE/'protocol.json')
    need(c.PROTOCOL['training_seed']==unit.seed==c.PROTOCOL['era_curriculum_first_seed'],'wrong training RNG root')
    device=c.torch_device('cuda' if stage=='curriculum' else 'cpu')
    c.seed_all(device)
    q_key='isaac' if stage=='curriculum' else 'cpu'
    need(runtime_profile()==q[q_key],'training runtime profile differs from qualification')
    # CPU epochs continue in the same immutable-generation ledger across attempts. A native
    # curriculum that was interrupted restarts at episode 1 and snapshots into a new attempt.
    parent=out.parents[2]/'epoch-checkpoints'
    parent.mkdir(exist_ok=True)
    need(parent.resolve()==parent,'aliased epoch storage')
    base=out/'episode-checkpoints' if stage=='curriculum' else parent/unit.key
    ck=Checkpoints(base,dict(manifest=spec['manifest'],qualification=spec['qualification'],unit=unit.key,
        recipe=spec['recipe'],data=POLICY['demo_sha256'],inputs=spec['input_hashes']))
    def completed_fit():
        r=read(out/'pilot_receipt.json')
        names=['pilot_receipt.json',*r['artifacts']]
        names+=['progress.jsonl'] if stage=='curriculum' else ['fresh_initialization.json']
        publish(dict(training=r,checkpoint_step=ck.latest()[0],artifacts=inventory(out,names)))
    if stage=='pretrain':
        encoder_hook(src,c,out,device,ck)
    elif stage=='bc':
        bc_hook(src,c,out,device,ck)
    else:
        import torch
        need(torch.cuda.get_device_name()==q['gpu_name'],'wrong CUDA device')
        def setup(p):
            app=original(p)
            try: isaac_identity(q)
            except BaseException:
                app.close(); raise
            return app
        original=c.kit_app
        c.kit_app=setup
        curriculum_hook(train,src,c,out,device,ck,stage_predecessor(spec['train']['pretrain'],out),completed_fit)
        return
    completed_fit()


def stream_draws(path):
    op=gzip.open if path.suffix=='.gz' else open
    with op(path,'rt',encoding='utf-8') as f:
        for line in f: yield from json.loads(line)['spawn_draws']


def durable_gzip(source,target):
    with source.open('rb') as src,target.open('xb') as f:
        with gzip.GzipFile(filename='',mode='wb',compresslevel=3,fileobj=f,mtime=0) as gz:
            shutil.copyfileobj(src,gz)
        f.flush(); os.fsync(f.fileno())
    import hashlib
    with gzip.open(target,'rb') as f:
        need(hashlib.file_digest(f,'sha256').hexdigest()==sha(source),'compressed trace byte mismatch')
    source.unlink()


def fly(spec,out,unit,q,publish):
    import torch
    need(runtime_profile()==q['isaac'],'evaluation runtime profile differs from qualification')
    need(torch.cuda.is_available() and torch.cuda.device_count()==1 and torch.cuda.get_device_name()==q['gpu_name'],
         'wrong CUDA environment')
    arm='era' if unit.arm==ARMS[0] else 'bc'
    path=spec['train']['curriculum' if arm=='era' else 'bc']
    assets={name:artifact(Path(path['out']),name) for name in path['model_hashes']}
    need({n:sha(p) for n,p in assets.items()}==path['model_hashes'],'wrong frozen model/bank before Kit')
    import random
    import numpy as np
    random.seed(unit.scenario)
    np.random.seed(unit.scenario)
    torch.manual_seed(unit.scenario)
    torch.set_num_threads(1)
    model=make_controller(arm,assets,path['model_hashes'],'direct-full-velocity' if arm=='bc' else None)
    start=time.monotonic()
    app=c.kit_app(out)
    startup=time.monotonic()-start
    try:
        runtime=isaac_identity(q)
        src=Path(spec['source']); c.bootstrap(src)
        from bruce_code.sim_shared import environment as archive
        import episode
        from bridge import Attempt, compare_draws, frozen_digest, pair_evidence
        from isaac_worker import _physics_defaults
        need(Path(archive.__file__).resolve()==src/'sim_shared/environment.py','archive source alias')
        episode.execute=pilot_execute
        before=frozen_digest(model)
        other=spec['reference']
        ref=None
        if other:
            prev=Path(other['out'])
            verify_files(prev,other['files'])
            stored=read(prev/'pre_action.json')
            ref=pair_evidence(stored['reset'],stored['first_action'],stored['exogenous'])
            need(ref==stored['digests'],'previous pre-action digests corrupt')
        t=time.monotonic()
        env=archive.SharedIsaacEnvironment(agent=None,seed=unit.scenario,difficulty_mode='fixed',difficulty_level=unit.difficulty)
        env.setup_environment(); env.world.reset()
        world=time.monotonic()-t
        rr=episode.run_episode(env,archive,model,controlled_replay,Attempt(out),unit.scenario,2000,
                               lambda:_physics_defaults(env.world),ref,difficulty=unit.difficulty)
        trace=out/'trace.jsonl'; replay=episode.verify_saved_trace(trace,model,controlled_replay)
        audit=actuator_audit(trace)
        need(replay['frames']==rr['frames'] and replay['decisions']==rr['decision_count']==audit['nonempty'] and
             replay['warnings']==rr['warning_count'] and replay['collisions']==rr['collision_count'] and
             replay['nonempty_observation_inference_verified']==bool(rr['decision_count']) and
             audit['empty']+audit['nonempty']==rr['frames'] and audit['physics_step_delta_every_frame']==1,
             'trace verification inconsistent')
        after=frozen_digest(model)
        need(before==after,'frozen model state changed')
        n=compare_draws([stream_draws(prev/'trace.jsonl.gz'),stream_draws(trace)]) if other else None
        actual=read(out/'pre_action.json')
        need(actual['digests']==pair_evidence(actual['reset'],actual['first_action'],actual['exogenous']),'self pairing inconsistency')
        result=dict(steps=rr['frames'], decisions=rr['decision_count'], warnings=rr['warning_count'],collisions=rr['collision_count'],
                    termination=rr['termination'],horizon=2000,dense_safe_progress=(rr['decision_count']-rr['warning_count']-rr['collision_count'])/max(rr['decision_count'],1),
                    pre_action=actual['digests'],shared_draws=n,reference_receipt=other['receipt_sha256'] if other else None,
                    trace_sha256=replay['trace_sha256'],trace_bytes=trace.stat().st_size,replay=replay,actuator=audit,
                    frozen_sha256=before,runtime=runtime,model_hashes=path['model_hashes'],
                    timing={**rr['timing'],'startup_seconds':startup,'world_setup_seconds':world})
        durable_gzip(trace,out/'trace.jsonl.gz')
        publish(dict(flight=result,artifacts=inventory(out,['pre_action.json','trace.jsonl.gz'])))
    finally:
        app.close()


def main(spec_path):
    spec=read(spec_path)
    unit=Unit(**spec['unit']); out=Path.cwd()
    need(spec_path.resolve()==out/'job.json' and read(out/'attempt.json')==dict(unit=unit.key,manifest=spec['manifest']),
         'worker must be started by the campaign supervisor')
    fd=int(os.environ['ERA_CAMPAIGN_LOCK_FD'])
    need(os.path.samefile(f'/proc/self/fd/{fd}',spec['lock']),'shared lock descriptor not inherited')
    manifest=Path(__file__).resolve().parents[2]/'manifest.json'
    need(sha(manifest)==spec['manifest'] and unit in schedule(read(manifest)['seeds']),'worker is not in the approved schedule')
    q=spec['runtime']
    def publish(result):
        # Kit may terminate the Python process in app.close(). Only the supervisor
        # can turn this candidate into a receipt after a clean process exit.
        for name in result['artifacts']:
            with artifact(out,name).open('rb') as stream: os.fsync(stream.fileno())
        put(out/'receipt_candidate.json',dict(unit=unit.key,manifest=spec['manifest'],qualification=spec['qualification'],
                                   recipe=spec['recipe'],input_hashes=spec['input_hashes'],**result))
    (fly if unit.stage=='flight' else fit)(spec,out,unit,q,publish)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--job',type=Path,required=True); a=p.parse_args(); main(a.job)
