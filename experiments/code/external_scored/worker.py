"""One external arm in the pinned ERA world; no imports across controller adapters."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

import numpy as np

from protocol import CODE, pair, sha
from bridge import (Attempt, Counters, KEY_SCHEMA, KeyedSpawner, canonical, cpu_array, detector,
                    freeze_goal, pair_evidence, vector)
from episode import snapshot
from isaac_worker import _physics_defaults, _shutdown_safe


def loop(env, archive, arm, step, attempt, scenario, level, limit, reference, physics):
    reset_start = time.perf_counter()
    env.ego_goal = freeze_goal(scenario, env.ego_start)
    env.load_scenario(scenario)
    env.world.reset()
    reset = snapshot(env, archive, physics())
    env.spawner = spawner = KeyedSpawner(env, archive.RuleBasedAdversarialSpawner, level, scenario)
    counters = Counters()
    totals = Counter()
    native_status = Counter()
    nav_branch = Counter()
    reset_time = time.perf_counter() - reset_start
    started = time.perf_counter()
    with attempt.open('trace.jsonl') as out:
        for i in range(limit):
            spawner.start(i)
            env.manage_intruders(current_step=i)
            if env.active_scenario_intruders:
                archive.apply_multiagent_intruder_behavior(env.intruder_controller, env.ego, env.active_scenario_intruders)
            # For NavRL, the shared detector is used solely to count benchmark decisions.
            events, radii, ids = detector(env, archive.DroneIntruder, archive.BirdIntruder)
            if i == 0:
                first = snapshot(env, archive, physics())
                first.update(object_ids=ids, events=[] if events is None else cpu_array(events).tolist(),
                             radii_m=[] if radii is None else cpu_array(radii).tolist())
                external = dict(schema=KEY_SCHEMA, scenario=scenario, difficulty=level, numpy_version=np.__version__,
                                goal_sampler='isolated RandomState then archived transform', goal=env.ego_goal.tolist(),
                                first_draws=spawner.ledger)
                pre = dict(reset=reset, first_action=first, exogenous=external,
                           digests=pair_evidence(reset, first, external))
                attempt.write('pre_action.json', pre)
                pair(pre, reference)  # Must pass before controller or setter is invoked.
            frame = dict(step=i, object_ids=ids, spawn_draws=spawner.ledger)
            try:
                frame.update(step(events, radii, ids, frame))
                post_events, post_radii = env.detection()
                post_pos = vector(env.ego.get_world_pose()[0])
                count, _, surface = env._extract_proximity_metrics(post_events, post_radii)
                outcome = counters.observe(bool(ids), np.linalg.norm(env.ego_goal-post_pos), surface,
                                           archive.SAFETY_THRESHOLD)
                frame.update(outcome=outcome, post_position=post_pos.tolist(), post_detected_count=count,
                             decision_count=counters.decisions)
                if arm == 'nmpc':
                    trace = frame['trace']
                    native_status[str(trace['native_status'])] += 1
                    totals['fallback_steps'] += trace['fallback_reason'] is not None
                    totals['deadline_misses'] += trace['deadline_missed']
                else:
                    a = frame['actuator']
                    nav_branch[a['branch']] += 1
                    totals['shield_calls'] += a['shield_status'] in ('ok', 'error')
                    totals['shield_failures'] += a['shield_status'] == 'error'
                    totals['shield_interventions'] += (a['shield_status'] == 'ok' and
                        max(abs(x-y) for x,y in zip(a['raw_world'], a['shielded_world'])) > 1e-5)
                totals['all_frame_collisions'] += outcome['collision']
                out.write(canonical(frame)+b'\n')
            except BaseException:
                attempt.write('failed_frame.json', frame)
                raise
            if outcome['goal_reached']:
                break
    trace_path = attempt.path/'trace.jsonl'
    return dict(arm=arm, difficulty=level, scenario=scenario, frames=counters.frames,
                decisions=counters.decisions, warnings=counters.warnings, collisions=counters.collisions,
                termination='goal_reached' if counters.goal_reached else 'horizon',
                score=counters.dense_safe_progress(), trace_sha256=sha(trace_path), trace_bytes=trace_path.stat().st_size,
                counters=dict(totals), native_status=dict(native_status), nav_branch=dict(nav_branch),
                reset_seconds=reset_time, loop_and_export_seconds=time.perf_counter()-started)


def worker(args):
    start = time.perf_counter()
    manifest = json.loads(args.manifest.read_bytes())
    if (manifest['arm'] != args.arm or [args.difficulty, args.scenario] not in manifest['schedule'] or
            manifest['horizon'] != 2000 or sha(args.manifest) != args.pin):
        raise ValueError('worker manifest or case mismatch')
    attempt = Attempt(Path.cwd())
    runtime = Attempt.create(attempt.path, 'kit').path
    sys.path.insert(0, str(CODE/('external_nmpc' if args.arm == 'nmpc' else 'external_navrl')))
    from isaacsim import SimulationApp
    app = SimulationApp({'headless': True, 'extra_args': ['--portable','--portable-root',str(runtime),
                       '--allow-root','--/exts/omni.kit.viewport.window/startup/disableWindowOnLoad=true',
                       '--/rtx/hydra/mdlMaterialWarmup=false', f'--/log/file={runtime/"kit.log"}']})
    startup = time.perf_counter() - start
    phase = 'archived world setup'
    with _shutdown_safe(attempt, app.close, lambda: phase):
        sys.path.insert(0, str(args.source/'scripts'))
        from _bootstrap import ensure_local_package
        ensure_local_package()
        from bruce_code.sim_shared import environment as archive
        if Path(archive.__file__).resolve() != args.source/'sim_shared/environment.py':
            raise ValueError('wrong ERA environment import')
        env = archive.SharedIsaacEnvironment(agent=None, seed=args.scenario, difficulty_mode='fixed',
                                             difficulty_level=args.difficulty)
        env.setup_environment()
        env.world.reset()
        phase = 'pinned controller initialization'
        if args.arm == 'nmpc':
            from adapter import Config, DT, SURFACE_CLEARANCE, decide, execute_absolute, observe
            from native import NativeSolver
            config = Config(manifest['controller']['horizon'], manifest['controller']['weight'])
            if (not np.isclose(env.dt, DT, atol=1e-8, rtol=0) or env.d_threshold != 3.0 or
                    archive.SAFETY_THRESHOLD != SURFACE_CLEARANCE):
                raise ValueError('simulator does not match NMPC interface')
            expected_hash = manifest['controller']['library_sha256']
            artifact = args.asset
            with NativeSolver(config, artifact, manifest['controller']['build_sha256']) as solver:
                before = sha(artifact/solver.identity['library'])
                if before != expected_hash:
                    raise ValueError('native solver hash mismatch before world step')
                def command(events, radii, ids, frame):
                    position = env.ego.get_world_pose()[0]
                    obs = observe(events, radii, ids, position, env.ego.get_linear_velocity(), env.ego_goal)
                    trace = decide(config, obs, solver.solve)
                    frame['trace'] = trace
                    actuator = execute_absolute(env, trace, record=lambda data: frame.update(actuator=data))
                    return dict(actuator=actuator, ego_position=vector(position).tolist())
                phase = 'NMPC paired episode'
                result = loop(env, archive, args.arm, command, attempt, args.scenario, args.difficulty,
                              manifest['horizon'], json.loads(args.reference), lambda: _physics_defaults(env.world))
                after = sha(artifact/solver.identity['library'])
        else:
            from adapter import NativeShield, NavRL
            from development import EGO_PRIM, ObservableSensor, control_step, make_cast, shield_identity
            from omni.physx import get_physx_scene_query_interface
            from carb import Float3
            import torch
            torch.set_num_threads(1)
            shield_identity(args.asset)
            policy = NavRL(NativeShield(args.asset))
            before = policy.state_sha256()
            expected_hash = manifest['controller']['actor_state_sha256']
            if before != expected_hash:
                raise ValueError('actor hash mismatch before world step')
            sensor = ObservableSensor(env.dt)
            cast = make_cast(get_physx_scene_query_interface(), Float3, EGO_PRIM)
            def command(_events, _radii, _ids, frame):
                direction = vector(env.ego_goal - env.ego_start)
                direction[2] = 0
                row = control_step(env, policy, sensor, cast, direction,
                                   record=lambda data: frame.update(actuator=data))
                return dict(actuator=row)
            phase = 'NavRL paired episode'
            result = loop(env, archive, args.arm, command, attempt, args.scenario, args.difficulty,
                          manifest['horizon'], json.loads(args.reference), lambda: _physics_defaults(env.world))
            after = policy.state_sha256()
        if before != expected_hash or after != before:
            raise ValueError('frozen controller hash mismatch')
        phase = 'publishing episode before Isaac shutdown'
        result.update(frozen=dict(before=before, after=after), startup_seconds=startup,
                      elapsed_before_shutdown_seconds=time.perf_counter()-start)
        attempt.write('episode.json', result)
        print(attempt.path/'episode.json', flush=True)
        phase = 'Isaac shutdown'


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for field in ('manifest','source','asset'):
        p.add_argument('--'+field, required=True, type=Path)
    for field in ('arm','difficulty','reference','pin'):
        p.add_argument('--'+field, required=True)
    p.add_argument('--scenario', required=True, type=int)
    worker(p.parse_args())
