"""Fresh process: reload newly trained state in the read-only ERA evaluator and bridge."""
import argparse
import json
from pathlib import Path
import sys
import time
import traceback

import common as c

START=time.perf_counter()
sys.path[:0]=[str(c.CODE/'sim_bridge'),str(c.CODE/'heldout_eval')]


def controlled_replay(trace):
    from controllers import replay
    if trace.get('pilot_command_contract')=='direct-full-velocity':
        from bridge import equivalent
        if trace['events']:
            equivalent(trace['policy_output'], trace['raw_model_output'], 'raw BC output')
            return {'command':trace['policy_output']}
        if trace['raw_model_output'] is not None:
            raise ValueError('BC policy output recorded for an empty observation')
        return {'command':trace['base_velocity']}
    return replay(trace)


def make_controller(arm, assets, hashes, contract=None):
    import torch
    from controllers import ERAEncoder, EraCPU, LyapunovStabilizer, _tensor, build_frozen
    if arm=='bc':
        if contract not in c.BC_CONTRACTS:
            raise ValueError('BC evaluation command contract missing')
        model=build_frozen('bc_il',{'bc_il':assets['bc_policy.pt'].read_bytes()})
        model._artifact_ids={'bc_il':hashes['bc_policy.pt']}
    else:
        # The fixed-artifact loader hardcodes 30,650 rows. Reuse its exact classes,
        # architecture and checks, but admit the new bank size instead of changing the scored loader.
        a,b=(torch.load(assets[name],map_location='cpu',weights_only=True) for name in
                ('agent_finetuned_99.pt','knowledge_bank_snapshot_99.pt'))
        encoder=ERAEncoder(13,128).float()
        encoder.load_state_dict(a['encoder'],strict=True)
        count=b['latents'].shape[0]
        if not 1 <= count <= 50000:
            raise ValueError('invalid new ERA bank size')
        psi=_tensor(a['Psi'],(128,128))
        gamma=a['Gamma']
        if gamma.shape==(3,128):
            gamma=gamma.T
        gamma=_tensor(gamma,(128,3))
        latents=_tensor(b['latents'],(count,128))
        actions=_tensor(b['actions'],(count,3))
        rel=_tensor(b['reliability'].reshape(-1),(count,))
        if torch.any(rel<0):
            raise ValueError('invalid new ERA reliability')
        model=EraCPU('era_ep100',encoder.eval().requires_grad_(False),psi,gamma,
             LyapunovStabilizer(128).eval(),latents,actions,rel,
             {'full_era_ep100':hashes['agent_finetuned_99.pt'],'full_era_bank':hashes['knowledge_bank_snapshot_99.pt']})
    original=model.decide
    def decide(*args):
        result=original(*args)
        result['raw_model_output']=result['policy_output'] if result['events'] else None
        result['pilot_command_contract']=contract or 'legacy-add-base'
        if contract=='direct-full-velocity' and result['events']:
            result['command']=result['raw_model_output']
        return result
    model.decide=decide
    return model


def pilot_execute(env,trace,replay,*,record=None):
    import numpy as np
    from bridge import execute,equivalent,vector
    if trace.get('pilot_command_contract')!='direct-full-velocity':
        return execute(env,trace,replay,record=record)
    target=trace['raw_model_output'] if trace['events'] else trace['base_velocity']
    command=vector(trace['command']).astype(np.float32)
    equivalent(command,target,'direct full velocity (or empty base)')
    computed=replay(trace)['command']
    equivalent(command,computed,'direct replay')
    payload=command.reshape(1,3).copy()
    env.ego_view.set_linear_velocities(payload)
    rb=vector(env.ego.get_linear_velocity()).tolist()
    data=dict(requested=command.tolist(), setter_argument=payload[0].tolist(), immediate_readback=rb,replayed=computed)
    if record:
        record(data)
    equivalent(computed,data['setter_argument'],'setter argument')
    equivalent(computed,rb,'immediate readback')
    env.world.step(render=False)
    data['post_physics_velocity']=vector(env.ego.get_linear_velocity()).tolist()
    return data


def validated_inputs(train,arm,approval):
    from pilot import external_stage
    r=external_stage(train, 'bc' if arm=='bc' else 'curriculum')[1]
    if arm=='era' and (r['completed_episodes']!=100 or r['final_episode_index']!=99):
        raise ValueError('ERA checkpoint not from Episode 100')
    if arm=='bc' and (r['epochs']!=10 or r['approval_sha256']!=c.sha(approval) or r['bc_contract']!=c.approval(approval)['bc_contract']):
        raise ValueError('BC checkpoint not from the declared command contract and final epoch')
    names={'bc_policy.pt'} if arm=='bc' else {'agent_finetuned_99.pt','knowledge_bank_snapshot_99.pt'}
    if set(r['artifacts'])!=names:
        raise ValueError('wrong pilot artifact set')
    return {name:train/name for name in names},r


def actuator_audit(path):
    """Audit all saved setters and immediate readbacks, independently of post-step velocity."""
    from bridge import equivalent, vector
    count = {'nonempty': 0, 'empty': 0}
    peak = 0.
    with path.open('r', encoding='utf-8') as source:
        for line in source:
            frame = json.loads(line)
            trace, act = frame['trace'], frame['actuator']
            target = vector(controlled_replay(trace)['command'])
            for key in ('requested', 'setter_argument', 'immediate_readback'):
                equivalent(target, act[key], key)
            vector(act['post_physics_velocity'])
            if frame['physics_step_after'] - frame['physics_step_before'] != 1:
                raise ValueError('saved physics step delta differs from one')
            peak = max(peak, float(max(abs(target - vector(act['immediate_readback'])))))
            count['nonempty' if trace['events'] else 'empty'] += 1
    return dict(**count, max_per_axis_readback_error_mps=peak, physics_step_delta_every_frame=1)


def worked_frame(path):
    from bridge import equivalent
    for line in path.open('r',encoding='utf-8'):
        f=json.loads(line)
        if not f['trace']['events']:
            continue
        t=f['trace']; a=f['actuator']; delta=f['physics_step_after']-f['physics_step_before']
        if delta!=1:
            raise ValueError('worked frame physics delta')
        for name in ('setter_argument','immediate_readback','requested','replayed'):
            equivalent(t['command'],a[name],name)
        return dict(zero_based_step=f['step'], raw_model_output_mps=t['raw_model_output'],
            base_velocity_mps=t['base_velocity'], intended_world_velocity_mps=t['command'],
            setter_argument_mps=a['setter_argument'], immediate_actuator_readback_mps=a['immediate_readback'],
            post_physics_velocity_mps=a['post_physics_velocity'], physics_before=f['physics_step_before'],
            physics_after=f['physics_step_after'], physics_delta=delta, object_ids=f['object_ids'], events=t['events'],
            max_per_axis_readback_error_mps=max(abs(x-y) for x,y in zip(t['command'],a['immediate_readback'])),
            command_contract=t['pilot_command_contract'],artifact_sha256=t['artifact_sha256'])
    return None


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arm',choices=['bc','era'],required=True)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--pins',type=Path,required=True)
    p.add_argument('--training',type=Path,required=True)
    p.add_argument('--reference',type=Path)
    p.add_argument('--approval',type=Path)
    a=p.parse_args()
    out=Path.cwd()
    if out.name!='validate-'+a.arm or not (out/'invocation.json').is_file():
        p.error('use the pilot supervisor')
    c.verify_stage(a.source,c.read(a.pins))
    files,r=validated_inputs(a.training,a.arm,a.approval)
    scenario, steps,difficulty=(c.PROTOCOL[x] for x in ('scenario','validation_max_steps','difficulty'))
    from bridge import smoke_difficulty
    if smoke_difficulty(scenario)!=difficulty:
        raise ValueError('pilot validation cannot evaluate a non-smoke scenario')
    reference=None
    if a.reference:
        from bridge import pair_evidence
        ref=c.read(a.reference)
        reference=pair_evidence(ref['reset'],ref['first_action'],ref['exogenous'])
        if reference!=ref['digests']:
            raise ValueError('saved ERA reference digests inconsistent')
    app_start=time.perf_counter()
    app=c.kit_app(out)
    startup=time.perf_counter()-app_start
    phase='archived imports'
    def mark(val):
        nonlocal phase
        phase=val
        print(f'pilot {a.arm}: {val}',flush=True)
    try:
        c.bootstrap(a.source)
        from bruce_code.sim_shared import environment as archive
        if Path(archive.__file__).resolve()!=a.source/'sim_shared/environment.py':
            raise ValueError('unexpected evaluator')
        from bridge import Attempt,frozen_digest
        from isaac_worker import _physics_defaults
        import episode
        import omni.kit.app
        import torch
        torch.set_num_threads(1)
        episode.execute=pilot_execute # isolated worker only; scored bundle remains untouched
        t=time.perf_counter()
        mark('load new trained controller')
        model=make_controller(a.arm,files,r['artifacts'],r.get('bc_contract'))
        load=time.perf_counter()-t
        before=frozen_digest(model)
        t=time.perf_counter()
        env=archive.SharedIsaacEnvironment(agent=None,seed=scenario,difficulty_mode='fixed',difficulty_level=difficulty)
        env.setup_environment()
        env.world.reset()
        setup=time.perf_counter()-t
        result=episode.run_episode(env,archive,model,controlled_replay,Attempt(out),scenario,steps,
                      lambda:_physics_defaults(env.world),reference,mark=mark,difficulty=difficulty)
        t=time.perf_counter()
        trace=out/'trace.jsonl'
        checked=episode.verify_saved_trace(trace,model,controlled_replay)
        for k,label in [('frames','frames'),('decisions','decision_count'),('warnings','warning_count'),('collisions','collision_count')]:
            if checked[k]!=result[label]: raise ValueError('trace counters differ from episode summary')
        work=worked_frame(trace)
        if work is None or not checked['nonempty_observation_inference_verified']:
            raise ValueError('no verified nonempty inference inside fixed validation budget')
        c.dump(out/'worked_frame.json',work)
        after=frozen_digest(model)
        if before!=after:
            raise ValueError('frozen parameters changed in evaluation')
        mark('write completion before Kit shutdown')
        artifacts={name:c.sha(out/name) for name in ('trace.jsonl','pre_action.json','worked_frame.json')}
        result['timing'].update(simulator_startup_seconds=startup,model_load_seconds=load,world_setup_seconds=setup,
                               verification_seconds=time.perf_counter()-t,python_entry_to_receipt_seconds=time.perf_counter()-START)
        c.dump(out/'receipt.json',dict(**result,protocol_sha256=c.sha(c.HERE/'protocol.json'),
            nonempty_inference_verified=True, saved_trace_verification=checked, actuator_audit=actuator_audit(trace),
            pre_action_sha256=artifacts['pre_action.json'],
            frozen_state_sha256={'before':before,'after':after}, artifacts=artifacts,
            frames_per_second=result['frames']/result['timing']['episode_seconds'], runtime={**c.profile(torch.device('cpu')),
                 'kit_build':getattr(omni.kit.app.get_app(),'get_build_version',lambda:None)(),
                 'simulator_observation_device':str(archive.device)}))
    except BaseException as e:
        c.dump(out/'worker_failure.json',dict(phase=phase,message=str(e),traceback=traceback.format_exc()))
        raise
    finally:
        app.close()

if __name__=='__main__':
    main()
