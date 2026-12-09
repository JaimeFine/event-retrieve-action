"""Isaac child for one manifest-bound scored clustering episode."""
import argparse
import json
from pathlib import Path
import sys
import time
import os
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/'sim_bridge'),str(HERE.parent/'heldout_eval')]
import harness
from bridge import Attempt, frozen_digest
from isaac_worker import _physics_defaults, _shutdown_safe


def main():
    p=argparse.ArgumentParser()
    for k in ('attempt','source','archive'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--arm',choices=('era_ep100','era_ep100_all_survivors'),required=True)
    p.add_argument('--scenario', type=int, required=True)
    p.add_argument('--steps',type=int,choices=(2000,),required=True)
    p.add_argument('--reference',required=True)
    a=p.parse_args(); reference=json.loads(a.reference)
    from scored import scenario_config
    difficulty, order = scenario_config(a.scenario)
    if (a.arm == order[0]) != (reference is None):
        p.error('reference required on the prescribed second arm only')
    manifest_sha = os.environ['ERA_CLUSTER_MANIFEST_SHA']
    if a.attempt.resolve(strict=True)!=Path.cwd() or a.attempt!=Path.cwd():p.error('exclusive working directory required')
    attempt=Attempt(a.attempt);runtime=Attempt.create(attempt.path,'kit').path;harness.ARCHIVE=a.archive.resolve(strict=True)
    start=time.perf_counter()
    from isaacsim import SimulationApp
    app=SimulationApp({'headless':True,'extra_args':['--portable','--portable-root',str(runtime),'--allow-root',
        '--/exts/omni.kit.viewport.window/startup/disableWindowOnLoad=true','--/rtx/hydra/mdlMaterialWarmup=false',f'--/log/file={runtime / "kit.log"}']})
    startup=time.perf_counter()-start;phase='imports'
    def mark(p):
        nonlocal phase
        phase=p;print(p,flush=True)
    with _shutdown_safe(attempt,app.close,lambda:phase):
        sys.path.insert(0,str(a.source/'scripts'))
        from _bootstrap import ensure_local_package
        ensure_local_package()
        from bruce_code.sim_shared import environment as archive
        if Path(archive.__file__).resolve()!=a.source/'sim_shared/environment.py':raise ValueError('unverified environment path')
        from adapter import AllSurvivors,replay
        from episode import run_episode,verify_saved_trace
        import torch
        torch.set_num_threads(1)
        mark('model load');core=harness.load_arm('era_ep100');before=frozen_digest(core)
        model=core if a.arm=='era_ep100' else AllSurvivors(core)
        mark('world setup');env=archive.SharedIsaacEnvironment(agent=None,seed=a.scenario,difficulty_mode='fixed',difficulty_level=difficulty)
        env.setup_environment();env.world.reset()
        result=run_episode(env,archive,model,replay,attempt,a.scenario,a.steps,lambda:_physics_defaults(env.world),reference,mark=mark,difficulty=difficulty)
        mark('trace verification');check=verify_saved_trace(attempt.path/'trace.jsonl',model,replay)
        for k1,k2 in [('frames','frames'),('decisions','decision_count'),('warnings','warning_count'),('collisions','collision_count')]:
            if check[k1]!=result[k2]:raise ValueError('counter mismatch: '+k1)
        from bridge import ATOL, vector
        from controllers import replay as original_replay
        import numpy as np

        max_error = 0.
        nonempty = changes = 0
        with (attempt.path/'trace.jsonl').open('rb') as traces:
            for line in traces:
                frame = json.loads(line)
                trace = frame['trace']
                command = vector(trace['command'])
                error = float(np.max(np.abs(command - vector(frame['actuator']['immediate_readback']))))
                max_error = max(max_error, error)
                if frame['physics_step_after'] - frame['physics_step_before'] != 1 or error > ATOL:
                    raise ValueError('invalid persisted actuator or physics evidence')
                if trace['events']:
                    nonempty += 1
                    ref = dict(trace, arm='era_ep100')
                    alternate = dict(trace, arm='era_ep100_all_survivors')
                    delta = vector(original_replay(ref)['command']) - vector(replay(alternate)['command'])
                    changes += bool(np.linalg.norm(delta) > 0.05)
        check.update(max_readback_error_per_axis_mps=max_error, one_step_per_command=True,
                     same_observation_nonempty=nonempty, selector_change_gt_0_05=changes)
        after=frozen_digest(core)
        if before!=after:raise ValueError('underlying frozen ERA state changed')
        result.update(saved_trace_verification=check,frozen_state_sha256=dict(before=before,after=after));result['timing']['startup_seconds']=startup
        result.update(unscored=False, score_manifest_sha256=manifest_sha)
        attempt.write('episode.json',result)  # before Kit fast shutdown

if __name__=='__main__':main()
