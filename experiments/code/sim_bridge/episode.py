"""Frozen ERA step order, without the legacy controller or writer."""
from dataclasses import asdict
import hashlib
import json
import time

import numpy as np

from bridge import (KEY_SCHEMA, KeyedSpawner, Counters, canonical, cpu_array, detector,
                    equivalent, execute, freeze_goal, pair_evidence, pair_gate, smoke_difficulty, vector)


def _body(prim):
    position, orientation = prim.get_world_pose()
    return dict(position=vector(position).tolist(), orientation_wxyz=vector(orientation, 4).tolist(),
                linear_velocity=vector(prim.get_linear_velocity()).tolist(),
                angular_velocity=vector(prim.get_angular_velocity()).tolist())


def snapshot(env, archive, physics):
    active = env.active_scenario_intruders
    controller = env.intruder_controller
    pool = []
    for item in env.intruders:
        state = dict(id=item.name, type=type(item).__name__, active=item in active,
                     radius_m=item.radius, **_body(item.prim))
        for name in ('base_velocity', 'velocity', 'step_count', 'dt', 'frequency', 'amplitude'):
            if hasattr(item, name):
                state[name] = cpu_array(getattr(item, name)).tolist()
        pool.append(state)
    ids = [x['id'] for x in pool]
    active_ids = [x.name for x in active]
    if (len(set(ids)) != len(ids) or len(set(active_ids)) != len(active_ids)
            or not set(active_ids) <= set(ids)):
        raise ValueError('invalid simulator pool identity')
    state = {name: getattr(controller, name) for name in (
        'step_count', 'response_gain', 'separation_gain', 'bird_wiggle_amp',
        'bird_wiggle_freq', 'max_speed', 'gamma', '_last_metric')}
    state['policy'] = {k: getattr(controller.policy, k) for k in ('response_gain', 'max_delta')}
    return dict(schema='era-physics-snapshot-v1', frame='world', scene_step=int(env.world.current_time_step_index),
                meters=True, ego=dict(radius_m=0.25, **_body(env.ego)), goal=env.ego_goal.tolist(),
                ordered_pool=pool, active_order=active_ids, world_physics=physics,
                sensors=dict(detection_threshold_m=env.d_threshold, safety_threshold_m=archive.SAFETY_THRESHOLD,
                             event_dtype='float32', device=str(archive.device)),
                intruder_controller=state, mode='fixed', profile=asdict(env.last_difficulty_profile),
                pool_limit=env.num_intruders, retire_distance=env.intruder_retire_distance,
                retire_below_z=env.intruder_retire_below_z)


def run_episode(env, archive, model, replay, attempt, scenario, steps, physics, reference, *, mark=lambda _: None, difficulty=None):
    if difficulty is None:
        difficulty = smoke_difficulty(scenario)
    started = time.perf_counter()
    mark('scenario reset and snapshot')
    env.ego_goal = freeze_goal(scenario, env.ego_start)
    env.load_scenario(scenario)
    env.world.reset()
    reset = snapshot(env, archive, physics() if callable(physics) else physics)
    spawner = KeyedSpawner(env, archive.RuleBasedAdversarialSpawner, difficulty, scenario)
    env.spawner = spawner
    counters = Counters()
    reset_seconds = time.perf_counter() - started
    loop_start = time.perf_counter()
    export_seconds = 0.
    mark('first spawn and intruder reaction')
    with attempt.open('trace.jsonl') as file:
        for index in range(steps):
            spawner.start(index)
            env.manage_intruders(current_step=index)
            if env.active_scenario_intruders:
                archive.apply_multiagent_intruder_behavior(env.intruder_controller, env.ego,
                                                            env.active_scenario_intruders)
            if index == 0:
                mark('first detection')
            events, radii, ids = detector(env, archive.DroneIntruder, archive.BirdIntruder)
            position = vector(env.ego.get_world_pose()[0])
            rows = None if events is None else cpu_array(events)
            step_before = int(env.world.current_time_step_index)
            if index == 0:
                mark('first-action snapshot and pairing')
                first = snapshot(env, archive, physics() if callable(physics) else physics)
                first.update(object_ids=ids, events=[] if rows is None else rows.tolist(),
                             radii_m=[] if radii is None else cpu_array(radii).tolist())
                external = dict(schema=KEY_SCHEMA, scenario=scenario, difficulty=difficulty,
                                numpy_version=np.__version__, goal_sampler='isolated RandomState then archived transform',
                                goal=env.ego_goal.tolist(), first_draws=spawner.ledger)
                evidence = pair_evidence(reset, first, external)
                attempt.write('pre_action.json', dict(reset=reset, first_action=first, exogenous=external,
                                                     digests=evidence))
                if reference is not None:
                    pair_gate(reference, evidence, lambda: None)
                mark('controller and physics loop')
            trace = model.decide(rows, position, env.ego_goal)
            if trace['events'] != ([] if rows is None else rows.tolist()):
                raise ValueError('controller trace events differ from the archived detector')
            frame = dict(step=index, t_s=index * env.dt, goal=env.ego_goal.tolist(),
                         ego_position=position.tolist(), object_ids=ids,
                         radii_m=[] if radii is None else cpu_array(radii).tolist(),
                         spawn_draws=spawner.ledger, physics_step_before=step_before, trace=trace)
            try:
                frame['actuator'] = execute(env, trace, replay, record=lambda x: frame.update(actuator=x))
                frame['physics_step_after'] = int(env.world.current_time_step_index)
                if frame['physics_step_after'] - step_before != 1:
                    raise ValueError('physics step index did not increase by one')
            except Exception:
                attempt.write('failed_frame.json', frame)
                raise
            post_events, post_radii = env.detection()
            post_pos = vector(env.ego.get_world_pose()[0])
            count, center, surface = env._extract_proximity_metrics(post_events, post_radii)
            outcome = counters.observe(bool(ids), np.linalg.norm(env.ego_goal - post_pos),
                                       surface, archive.SAFETY_THRESHOLD)
            frame.update(outcome=outcome, post_position=post_pos.tolist(), post_detected_count=count,
                         post_min_center_distance=center, decision_count=counters.decisions)
            exporting = time.perf_counter()
            file.write(canonical(frame) + b'\n')
            export_seconds += time.perf_counter() - exporting
            if outcome['goal_reached']:
                break
        flushing = time.perf_counter()
        file.flush()
        export_seconds += time.perf_counter() - flushing
    return dict(arm=model.arm, scenario=scenario, difficulty=difficulty, requested_horizon=steps,
                frames=counters.frames, decision_count=counters.decisions,
                warning_count=counters.warnings, collision_count=counters.collisions,
                termination='goal_reached' if counters.goal_reached else 'horizon',
                final_goal_distance_m=outcome['goal_distance'],
                trace_bytes=(attempt.path / 'trace.jsonl').stat().st_size,
                artifact_sha256=trace.get('artifact_sha256', {}),
                timing=dict(reset_seconds=reset_seconds, episode_seconds=time.perf_counter() - loop_start,
                            trace_export_seconds=export_seconds), unscored=True)


def verify_saved_trace(path, model, replay):
    """Read only our declared stream. Verify every command and one nonempty inference."""
    if path.resolve(strict=True) != path or not path.is_file():
        raise ValueError('declared trace is missing or aliases another path')
    h = hashlib.sha256()
    frames = decisions = warnings = collisions = 0
    checked_inference = False
    with path.open('rb') as source:
        for line in source:
            h.update(line)
            frame = json.loads(line)
            trace = frame['trace']
            cmd = replay(trace)['command']
            equivalent(cmd, frame['actuator']['immediate_readback'], 'saved immediate readback')
            equivalent(cmd, frame['actuator']['setter_argument'], 'saved setter argument')
            equivalent(cmd, trace['command'], 'saved requested command')
            if frame['step'] != frames:
                raise ValueError('trace frame order mismatch')
            if len(frame['object_ids']) != len(trace['events']):
                raise ValueError('saved trace object alignment mismatch')
            frames += 1
            if trace['events']:
                decisions += 1
                if not checked_inference:
                    rerun = model.decide(trace['events'], frame['ego_position'], frame['goal'])
                    equivalent(cmd, rerun['command'], 'saved observation inference')
                    if rerun['artifact_sha256'] != trace['artifact_sha256']:
                        raise ValueError('saved observation inference artifact mismatch')
                    checked_inference = True
            outcome = frame['outcome']
            if not outcome['goal_reached']:
                warnings += outcome['warning']
                collisions += outcome['collision']
    return dict(trace_sha256=h.hexdigest(), frames=frames, decisions=decisions, warnings=warnings,
                collisions=collisions, nonempty_observation_inference_verified=checked_inference)
