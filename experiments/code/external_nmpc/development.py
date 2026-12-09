"""Run one declared, unscored ERA native NMPC development case on Linux Isaac Sim."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from adapter import BACKEND, Config, DT, SURFACE_CLEARANCE, decide, execute_absolute, observe
from bridge import Attempt, Counters, KEY_SCHEMA, KeyedSpawner, canonical, detector, freeze_goal, pair_evidence, vector
from matrix import STEPS, plan
from native import NativeSolver, identity, sha256
from smoke import _bundle_pins, _child_env, _read, _require_worker_success, _stop_group, harness, stage_sources

HERE = Path(__file__).resolve().parent


def validate(seed, config):
    for row in plan()['cases']:
        if (row['seed'], row['horizon'], row['weight']) == (seed, config.horizon, config.weight):
            return row['difficulty']
    raise ValueError(f'seed {seed} is outside the locked development matrix')


def episode(env, archive, solver, attempt, seed, difficulty, physics):
    from episode import snapshot

    if (not np.isclose(env.dt, DT, rtol=0, atol=1e-8)
            or not np.isclose(env.world.get_physics_dt(), DT, rtol=0, atol=1e-8)
            or env.d_threshold != 3.0 or archive.SAFETY_THRESHOLD != SURFACE_CLEARANCE):
        raise ValueError('simulator timestep, shared detector range or safety threshold differs from the locked contract')
    env.ego_goal = freeze_goal(seed, env.ego_start)
    env.load_scenario(seed)
    env.world.reset()
    reset = snapshot(env, archive, physics())
    spawner = KeyedSpawner(env, archive.RuleBasedAdversarialSpawner, difficulty, seed)
    env.spawner = spawner
    counters = Counters()
    all_frame_collisions = failures = misses = 0
    statuses = {}
    with attempt.open('trace.jsonl') as traces:
        for index in range(STEPS):
            spawner.start(index)
            env.manage_intruders(current_step=index)
            if env.active_scenario_intruders:
                archive.apply_multiagent_intruder_behavior(env.intruder_controller, env.ego,
                                                            env.active_scenario_intruders)
            events, radii, ids = detector(env, archive.DroneIntruder, archive.BirdIntruder)
            position = vector(env.ego.get_world_pose()[0])
            obs = observe(events, radii, ids, position, env.ego.get_linear_velocity(), env.ego_goal)
            if index == 0:
                first = snapshot(env, archive, physics())
                first.update(object_ids=ids, events=obs.rows.tolist(), radii_m=obs.radii.tolist())
                external = dict(schema=KEY_SCHEMA, scenario=seed, difficulty=difficulty,
                                numpy_version=np.__version__, goal_sampler='isolated RandomState then archived transform',
                                goal=env.ego_goal.tolist(), first_draws=spawner.ledger)
                attempt.write('pre_action.json', dict(reset=reset, first_action=first, exogenous=external,
                              digests=pair_evidence(reset, first, external)))
            trace = decide(solver.config, obs, solver.solve)
            trace['native_library_sha256'] = solver.identity['library_sha256']
            trace['native_build_sha256'] = solver.identity['manifest_sha256']
            frame = dict(step=index, t_s=index*DT, goal=env.ego_goal.tolist(), ego_position=position.tolist(),
                         object_ids=ids, radii_m=obs.radii.tolist(), spawn_draws=spawner.ledger, trace=trace)
            try:
                frame['actuator'] = execute_absolute(env, trace, record=lambda data: frame.update(actuator=data))
                after_events, after_radii = env.detection()
                after_pos = vector(env.ego.get_world_pose()[0])
                count, center, surface = env._extract_proximity_metrics(after_events, after_radii)
                outcome = counters.observe(bool(ids), np.linalg.norm(env.ego_goal-after_pos), surface,
                                           archive.SAFETY_THRESHOLD)
                frame.update(outcome=outcome, post_position=after_pos.tolist(), post_detected_count=count,
                             post_min_center_distance=center, decision_count=counters.decisions)
                traces.write(canonical(frame)+b'\n')
                traces.flush()
            except Exception:
                attempt.write('failed_frame.json', frame)
                raise
            all_frame_collisions += outcome['collision']
            failures += trace['fallback_reason'] is not None
            misses += trace['deadline_missed']
            status = str(trace['native_status'])
            statuses[status] = statuses.get(status, 0)+1
            if outcome['goal_reached']:
                break
    return dict(unscored=True, arm=BACKEND, seed=seed, difficulty=difficulty, horizon=solver.config.horizon,
                weight=solver.config.weight, requested_horizon_steps=STEPS, frames=counters.frames,
                decision_count=counters.decisions, warning_count=counters.warnings,
                collision_count=counters.collisions, any_collision=all_frame_collisions > 0,
                all_frame_collision_count=all_frame_collisions, dense_score=counters.dense_safe_progress(),
                termination='goal_reached' if counters.goal_reached else 'horizon',
                final_goal_distance_m=outcome['goal_distance'], fallback_steps=failures, deadline_misses=misses,
                native_status_counts=statuses, trace_sha256=sha256(attempt.path/'trace.jsonl'))


def worker(args, config, difficulty):
    from isaac_worker import _physics_defaults, _shutdown_safe

    attempt = Attempt(Path.cwd())
    runtime = Attempt.create(attempt.path, 'kit').path
    with NativeSolver(config, args.artifact, args.build_sha256) as solver:
        attempt.write('native_identity.json', solver.identity)
        from isaacsim import SimulationApp
        app = SimulationApp({'headless': True, 'extra_args': ['--portable', '--portable-root', str(runtime),
                             '--allow-root', '--/exts/omni.kit.viewport.window/startup/disableWindowOnLoad=true',
                             '--/rtx/hydra/mdlMaterialWarmup=false', f'--/log/file={runtime / "kit.log"}']})
        phase = 'archived imports'
        with _shutdown_safe(attempt, app.close, lambda: phase):
            source = attempt.path/'archived_src'
            sys.path.insert(0, str(source/'scripts'))
            from _bootstrap import ensure_local_package
            ensure_local_package()
            from bruce_code.sim_shared import environment as archive
            if Path(archive.__file__).resolve() != source/'sim_shared/environment.py':
                raise RuntimeError('unexpected archive module')
            phase = 'world setup'
            env = archive.SharedIsaacEnvironment(agent=None, seed=args.scenario, difficulty_mode='fixed',
                                                 difficulty_level=difficulty)
            env.setup_environment()
            env.world.reset()
            phase = 'closed-loop development'
            result = episode(env, archive, solver, attempt, args.scenario, difficulty,
                             lambda: _physics_defaults(env.world))
            attempt.write('episode.json', result)


def launch(args, config, difficulty):
    attempt = Attempt.create(args.run_root.absolute(), args.run_id)
    started = time.perf_counter()
    try:
        harness.ARCHIVE = args.archive.resolve(strict=True)
        artifact = args.artifact.resolve(strict=True)
        _, build = identity(config, artifact, args.build_sha256)
        isaac_python = args.isaac_python.absolute()
        if not isaac_python.is_file():
            raise FileNotFoundError(isaac_python)
        if json.loads((HERE/'DEVELOPMENT_MATRIX.json').read_bytes()) != plan():
            raise ValueError('declared matrix does not match the frozen development plan')
        code_pins = {p.name: sha256(p) for p in HERE.glob('*.py')}
        attempt.write('manifest.json', dict(unscored=True, case=dict(seed=args.scenario, difficulty=difficulty,
                      horizon=config.horizon, weight=config.weight), steps=STEPS, timeout_s=args.timeout,
                      archive_sha256=harness.ARCHIVE_SHA, build=build, code_sha256=code_pins,
                      bridge_sha256=_bundle_pins(), matrix_sha256=sha256(HERE/'DEVELOPMENT_MATRIX.json')))
        _, pins = stage_sources(attempt)
        attempt.write('source_sha256.json', pins)
        argv = [str(isaac_python), '-B', str(Path(__file__).resolve()), '--worker',
                '--scenario', str(args.scenario), '--horizon', str(config.horizon), '--weight', config.weight,
                '--artifact', str(artifact), '--build-sha256', args.build_sha256]
        attempt.write('launch.json', {'argv': argv})
        with attempt.open('console.log') as log:
            proc = subprocess.Popen(argv, cwd=attempt.path, env=_child_env(attempt),
                                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                _require_worker_success(attempt, proc.wait(timeout=args.timeout))
            finally:
                _stop_group(proc)
        result = _read(attempt, 'episode.json')
        expected = (True, args.scenario, difficulty, config.horizon, config.weight)
        actual = tuple(result.get(k) for k in ('unscored','seed','difficulty','horizon','weight'))
        if actual != expected or result['trace_sha256'] != sha256(attempt.path/'trace.jsonl'):
            raise ValueError('episode identity or trace digest mismatch')
        if sha256(harness.ARCHIVE) != harness.ARCHIVE_SHA:
            raise ValueError('read-only archive digest changed')
        attempt.write('summary.json', dict(result, elapsed_wall_s=time.perf_counter()-started))
    except BaseException as exc:
        attempt.write('failure.json', dict(unscored=True, seed=args.scenario, difficulty=difficulty,
                      horizon=config.horizon, weight=config.weight, error=f'{type(exc).__name__}: {exc}'))
        raise
    print(attempt.path/'summary.json')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--scenario', type=int, required=True)
    p.add_argument('--horizon', type=int, required=True)
    p.add_argument('--weight', choices=['0.1','0.2'], required=True)
    p.add_argument('--artifact', type=Path, required=True)
    p.add_argument('--build-sha256', required=True)
    p.add_argument('--archive', type=Path)
    p.add_argument('--run-root', type=Path)
    p.add_argument('--run-id')
    p.add_argument('--isaac-python', type=Path)
    p.add_argument('--timeout', type=int, default=1200)
    args = p.parse_args()
    try:
        config = Config(args.horizon, args.weight)
        difficulty = validate(args.scenario, config)
    except ValueError as exc:
        p.error(str(exc))
    if sys.platform != 'linux':
        p.error('the Isaac development launcher targets Linux')
    if args.worker:
        worker(args, config, difficulty)
    else:
        if not all((args.archive, args.run_root, args.run_id, args.isaac_python)) or args.timeout <= 0:
            p.error('supervisor requires archive, run-root, run-id, isaac-python and a positive timeout')
        launch(args, config, difficulty)


if __name__ == '__main__':
    main()
