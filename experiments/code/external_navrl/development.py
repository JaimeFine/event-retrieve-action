"""Unscored NavRL-3D development worker. No simulator import except in the Linux CLI."""
import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parent
CODE = ROOT.parent
sys.path.insert(0, str(CODE / 'sim_bridge'))
from bridge import (Attempt, Counters, KEY_SCHEMA, KeyedSpawner, canonical,
                    equivalent, freeze_goal, pair_evidence, vector)

ARCHIVE = ROOT.parents[1] / 'evidence_archive/2026-11-24-local-v1/era-baseline.zip'
SCENARIO = 7241100
LABEL = 'NavRL-3D with repaired native shield'
RANGE_M = 4.0
H, V = 36, 4
EGO_PRIM = '/World/ego_drone'
GROUND_Z_CUTOFF_M = .08
JOIN_M = .65
MATCH_M = .65
MIN_SIZE_M = .25


def difficulty(scenario):
    if type(scenario) is not int or scenario != SCENARIO:
        raise ValueError(f'only the unscored medium development ID {SCENARIO} is allowed')
    return 'medium'


def file_sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def stage_sources(attempt, archive):
    pins = json.loads((ROOT/'era_bridge_pins.json').read_bytes())
    for path, expected in pins['bridge_sha256'].items():
        if file_sha(CODE / path) != expected:
            raise ValueError(f'ERA bridge code differs from pin: {path}')
    root = Attempt.create(attempt.path, 'archived_src').path
    with Path(archive).open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != pins['archive_sha256']:
            raise ValueError('wrong ERA source archive')
        f.seek(0)
        with zipfile.ZipFile(f) as z:
            for name, expected in pins['source_sha256'].items():
                data = z.read('project/src/' + name)
                if hashlib.sha256(data).hexdigest() != expected:
                    raise ValueError(f'ERA archive source differs from pin: {name}')
                target = root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open('xb') as out:
                    out.write(data)
    return root, pins['source_sha256']


def make_cast(query, float3, ego_path):
    """Select the nearest non-ego collider even when raycast_all is unordered."""
    def cast(origin, direction):
        best = None

        def report(hit):
            nonlocal best
            # Only path-based exclusion is our own collider. No per-obstacle IDs
            # or types leave this query, and deeper hits never reach the policy.
            def ego(path):
                path = str(path)
                return path == ego_path or path.startswith(ego_path + '/')
            if ego(hit.rigid_body) or ego(hit.collision):
                return True
            depth = float(hit.distance)
            if not math.isfinite(depth) or not 0 <= depth <= RANGE_M:
                raise ValueError(f'PhysX returned invalid raycast depth {depth}')
            if best is None or depth < best:
                best = depth
            return True

        query.raycast_all(float3(*map(float, origin)), float3(*map(float, direction)), RANGE_M, report)
        return None if best is None else origin + best*direction
    return cast


@dataclass
class Cluster:
    first_ray: int
    center: np.ndarray
    extent: np.ndarray


def clusters(ends, mask):
    # 4-connected beam-index components, including 350°/0° wrap. A jump in
    # hit point terminates a component even if the ray indices are adjacent.
    unseen = set(np.flatnonzero(mask & (ends[:,2] > GROUND_Z_CUTOFF_M)).tolist())
    while unseen:
        first = min(unseen)
        stack = [first]; unseen.remove(first)
        group = []
        while stack:
            i = stack.pop(); group.append(i)
            h, v = divmod(i, V)
            neighbors = [((h+dh) % H)*V+v for dh in (-1, 1)]
            neighbors.extend(h*V+w for w in (v-1, v+1) if 0 <= w < V)
            for j in neighbors:
                if j in unseen and np.linalg.norm(ends[i]-ends[j]) <= JOIN_M:
                    unseen.remove(j); stack.append(j)
        pts = ends[sorted(group)]
        yield Cluster(first, pts.mean(axis=0), np.maximum(np.ptp(pts, axis=0), MIN_SIZE_M))


class ObservableSensor:
    def __init__(self, dt):
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError('invalid sensor sampling interval')
        self.dt = dt
        self.previous = []

    def read(self, origin, heading, cast):
        from adapter import ray_directions
        origin = vector(origin)
        rays = ray_directions(heading)
        ends = origin + RANGE_M*rays
        mask = np.zeros(H*V, dtype=bool)
        for i, ray in enumerate(rays):
            hit = cast(origin, ray)
            if hit is not None:
                ends[i] = vector(hit)
                mask[i] = True
        current = list(clusters(ends, mask))
        distances = sorted((float(np.linalg.norm(c.center-p.center)), i, j)
                           for i, c in enumerate(current) for j, p in enumerate(self.previous))
        velocities = np.zeros((len(current), 3))
        matched_current, matched_previous = set(), set()
        for distance, i, j in distances:
            if distance > MATCH_M:
                break
            if i not in matched_current and j not in matched_previous:
                velocities[i] = (current[i].center-self.previous[j].center)/self.dt
                matched_current.add(i); matched_previous.add(j)
        self.previous = current
        order = sorted(range(len(current)), key=lambda i: (np.linalg.norm(current[i].center-origin),
                                                           current[i].first_ray))
        tracks = [(current[i].center.tolist(), velocities[i].tolist(), current[i].extent.tolist())
                  for i in order[:5]]
        return ends, mask, tracks


def control_step(env, policy, sensor, cast, start_to_goal, *, before=None, record=None):
    """Use the ERA world-frame setter, immediate readback gate, and one physics step."""
    position, orientation = env.ego.get_world_pose()
    position = vector(position)
    velocity = vector(env.ego.get_linear_velocity())
    heading = math.atan2(start_to_goal[1], start_to_goal[0])
    rays, mask, tracks = sensor.read(position, heading, cast)
    result = policy.decide(position, velocity, env.ego_goal, start_to_goal, rays, tracks)
    payload = vector(result['command']).astype(np.float32).reshape(1,3)
    evidence = dict(**result, frame='world', units='m/s', position=position.tolist(),
                    orientation_wxyz=vector(orientation, 4).tolist(), incoming_world=velocity.tolist(),
                    tracking_heading_rad=heading, shield_transport='native_callback_subprocess_no_ros',
                    planned_world=payload[0].tolist(), ray_endpoints_world=rays.tolist(),
                    ray_hit_mask=mask.tolist(), tracks_world=tracks,
                    physics_step_before=int(env.world.current_time_step_index))
    if before is not None:
        before(evidence)
    if record is not None:
        record(evidence)
    env.ego_view.set_linear_velocities(payload)
    evidence['applied_world'] = evidence['planned_world']
    evidence['immediate_readback_world'] = vector(env.ego.get_linear_velocity()).tolist()
    equivalent(evidence['applied_world'], evidence['immediate_readback_world'], 'NavRL immediate readback')
    env.world.step(render=False)
    evidence['physics_step_after'] = int(env.world.current_time_step_index)
    if evidence['physics_step_after'] - evidence['physics_step_before'] != 1:
        raise ValueError('physics step index did not increase by one')
    evidence['post_physics_world'] = vector(env.ego.get_linear_velocity()).tolist()
    return evidence


def run_episode(env, archive, policy, cast, attempt, steps, physics_snapshot):
    from episode import snapshot
    level = difficulty(SCENARIO)
    env.ego_goal = freeze_goal(SCENARIO, env.ego_start)
    env.load_scenario(SCENARIO)
    env.world.reset()
    reset = snapshot(env, archive, physics_snapshot())
    env.spawner = spawner = KeyedSpawner(env, archive.RuleBasedAdversarialSpawner, level, SCENARIO)
    direction = vector(env.ego_goal - env.ego_start)
    direction[2] = 0
    sensor = ObservableSensor(env.dt)
    counters = Counters()
    branch_counts, statuses = {}, {}

    def first_snapshot(evidence):
        first = snapshot(env, archive, physics_snapshot())
        # The observable NavRL input is not equivalent to the ERA event tensor.
        # Save its own evidence rather than asserting a cross-controller digest match.
        first['sensor'] = {k: evidence[k] for k in ('ray_hit_mask','ray_endpoints_world','tracks_world')}
        external = dict(schema=KEY_SCHEMA, scenario=SCENARIO, difficulty=level, numpy_version=np.__version__,
                        goal_sampler='isolated RandomState then archived transform', goal=env.ego_goal.tolist(),
                        first_draws=spawner.ledger)
        attempt.write('pre_action.json', dict(reset=reset, first_action=first, exogenous=external,
                                              digests=pair_evidence(reset, first, external)))

    with attempt.open('trace.jsonl') as out:
        for i in range(steps):
            spawner.start(i)
            env.manage_intruders(current_step=i)
            if env.active_scenario_intruders:
                archive.apply_multiagent_intruder_behavior(env.intruder_controller, env.ego,
                                                            env.active_scenario_intruders)
            partial = dict(step=i)
            try:
                row = control_step(env, policy, sensor, cast, direction, before=first_snapshot if i==0 else None,
                                   record=lambda evidence: partial.update(actuator=evidence))
            except Exception as exc:
                attempt.write('failed_frame.json', dict(**partial, error=str(exc)))
                raise
            # Benchmark bookkeeping only; this detector's privileged state never
            # feeds the policy, ray construction, shield, or temporal association.
            post_events, radii = env.detection()
            post = vector(env.ego.get_world_pose()[0])
            count, _, surface = env._extract_proximity_metrics(post_events, radii)
            outcome = counters.observe(any(row['ray_hit_mask']),
                                       np.linalg.norm(env.ego_goal - post), surface, archive.SAFETY_THRESHOLD)
            branch_counts[row['branch']] = branch_counts.get(row['branch'], 0)+1
            statuses[row['shield_status']] = statuses.get(row['shield_status'], 0)+1
            frame = dict(step=i, t_s=i*env.dt, spawn_draws=spawner.ledger, actuator=row,
                         post_position=post.tolist(), archive_post_detector_count=count, outcome=outcome)
            out.write(canonical(frame)+b'\n')
            out.flush()
            if outcome['goal_reached']:
                break
    return dict(unscored=True, label=LABEL, difficulty=level, scenario=SCENARIO, steps=counters.frames,
                termination='goal_reached' if counters.goal_reached else 'step_limit',
                branch_counts=branch_counts, shield_status_counts=statuses)


def shield_identity(path):
    from build_shield import COMMIT, REPAIR, verify_upstream
    verify_upstream()
    receipt = json.loads(path.with_name('shield_build.json').read_bytes())
    if (receipt['commit'] != COMMIT or receipt['repair'] != REPAIR or
            receipt['executable_sha256'] != file_sha(path)):
        raise ValueError('native shield does not match its repaired build receipt')
    for name, checksum in receipt['inputs_sha256'].items():
        pinned = (ROOT / name).resolve(strict=True)
        if not pinned.is_relative_to(ROOT) or file_sha(pinned) != checksum:
            raise ValueError(f'changed build input: {name}')
    return receipt


def finish_episode(attempt, result, app):
    attempt.write('summary.json', result)
    print(attempt.path/'summary.json', flush=True)
    app.close()


def main():
    started = time.monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scenario', type=int, required=True, choices=[SCENARIO])
    p.add_argument('--steps', type=int, default=32)
    p.add_argument('--out-root', type=Path, required=True)
    p.add_argument('--run-id', required=True)
    p.add_argument('--archive', type=Path, default=ARCHIVE)
    p.add_argument('--shield', type=Path, default=ROOT/'build/navrl_shield')
    args = p.parse_args()
    difficulty(args.scenario)
    if not 1 <= args.steps <= 2000:
        p.error('--steps must be 1–2000')
    if sys.platform != 'linux':
        p.error('live development requires the separate Linux Isaac task')
    out = args.out_root.resolve(strict=True)
    if not out.is_relative_to(ROOT) or out == ROOT or any(out.is_relative_to(protected) for protected in
                                                           (ROOT/'upstream', ROOT/'build')):
        p.error('use a dedicated existing output root below external_navrl, outside build/upstream')
    shield_path = args.shield.resolve(strict=True)
    archive_path = args.archive.resolve(strict=True)
    receipt = shield_identity(shield_path)
    attempt = Attempt.create(out, args.run_id)
    phase = 'pinned source staging'
    app = None
    try:
        stage, pins = stage_sources(attempt, archive_path)
        attempt.write('launch.json', dict(label=LABEL, scenario=args.scenario, difficulty='medium',
                                          requested_steps=args.steps, unscored=True, source_sha256=pins,
                                          shield=str(shield_path), shield_build=receipt))
        phase = 'attempt runtime setup'
        for key in ('XDG_CACHE_HOME','XDG_CONFIG_HOME','XDG_DATA_HOME','XDG_RUNTIME_DIR','TMPDIR','CUDA_CACHE_PATH',
                    'TORCH_HOME','HF_HOME'):
            os.environ[key] = str(Attempt.create(attempt.path, key.lower()).path)
        os.environ['TMP'] = os.environ['TEMP'] = os.environ['TMPDIR']
        os.environ['OMP_NUM_THREADS'] = '1'
        os.chdir(attempt.path)
        runtime = Attempt.create(attempt.path, 'kit').path
        phase = 'simulation app startup'
        from isaacsim import SimulationApp
        app = SimulationApp({'headless': True, 'extra_args': ['--portable','--portable-root',str(runtime),
                             '--allow-root','--/exts/omni.kit.viewport.window/startup/disableWindowOnLoad=true',
                             '--/rtx/hydra/mdlMaterialWarmup=false', f'--/log/file={runtime/"kit.log"}']})
        phase = 'archived imports and frozen weights'
        sys.path.insert(0, str(stage/'scripts'))
        from _bootstrap import ensure_local_package
        ensure_local_package()
        from bruce_code.sim_shared import environment as archive
        if Path(archive.__file__).resolve() != stage/'sim_shared/environment.py':
            raise RuntimeError('unexpected archived ERA environment module')
        from adapter import NativeShield, NavRL
        from isaac_worker import _physics_defaults
        from omni.physx import get_physx_scene_query_interface
        from carb import Float3
        import torch
        torch.set_num_threads(1)
        policy = NavRL(NativeShield(shield_path))
        frozen_before = policy.state_sha256()
        phase = 'ERA world setup'
        env = archive.SharedIsaacEnvironment(agent=None, seed=SCENARIO, difficulty_mode='fixed',
                                             difficulty_level='medium')
        env.setup_environment()
        env.world.reset()
        phase = 'unscored NavRL-3D development episode'
        result = run_episode(env, archive, policy, make_cast(get_physx_scene_query_interface(), Float3, EGO_PRIM),
                             attempt, args.steps, lambda: _physics_defaults(env.world))
        frozen_after = policy.state_sha256()
        if frozen_after != frozen_before:
            raise ValueError('frozen actor changed during development episode')
        result['actor_state_sha256'] = dict(before=frozen_before, after=frozen_after)
        result['elapsed_before_shutdown_s'] = time.monotonic() - started
        result['trace_sha256'] = file_sha(attempt.path/'trace.jsonl')
        result['trace_bytes'] = (attempt.path/'trace.jsonl').stat().st_size
        phase = 'simulation shutdown'
        finish_episode(attempt, result, app)
        app = None
    except BaseException:
        attempt.write('failure.json', dict(phase=phase, traceback=traceback.format_exc()))
        raise
    finally:
        if app is not None:
            app.close()


if __name__ == '__main__':
    main()
