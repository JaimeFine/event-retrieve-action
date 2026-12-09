"""Observation, prediction, solution checks and absolute world-velocity adapter."""
from dataclasses import dataclass
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'sim_bridge'))
from bridge import cpu_array, execute, vector
from matrix import CONFIGS

DT = 0.05
MAX_SPEED = 5.0
MAX_ACCEL = 6.0
EGO_RADIUS = 0.25
SURFACE_CLEARANCE = 1.0
SLOTS = 8
RANK_WINDOW = 2.0
TOL = 1e-5
BACKEND = 'native_acados_dynamic_nmpc'
MAX_AXIS_SPEED = MAX_SPEED / np.sqrt(3.)


@dataclass(frozen=True)
class Config:
    horizon: int
    weight: str

    def __post_init__(self):
        if type(self.horizon) is not int or (self.horizon, self.weight) not in CONFIGS:
            raise ValueError('configuration is outside the locked development grid')

    @property
    def model(self):
        return f'era_dyn_h{self.horizon}_r{self.weight[-1]}'


@dataclass(frozen=True)
class Observation:
    x0: np.ndarray
    goal: np.ndarray
    ids: tuple
    rows: np.ndarray
    radii: np.ndarray

    @property
    def velocity(self):
        return self.x0[3:]


def observe(events, radii, ids, position, velocity, goal):
    ids = tuple(ids)
    rows = np.empty((0, 13)) if events is None else cpu_array(events).astype(float)
    sizes = np.empty(0) if radii is None else cpu_array(radii).astype(float)
    velocity = vector(velocity).astype(float)
    goal = vector(goal).astype(float) - vector(position).astype(float)
    if (rows.shape != (len(ids), 13) or sizes.shape != (len(ids),)
            or not all(isinstance(i, str) and i for i in ids) or len(set(ids)) != len(ids)
            or not np.isfinite(rows).all() or not np.isfinite(sizes).all() or (sizes < 0).any()
            or not np.allclose(rows[:, 7:10], velocity, atol=TOL, rtol=0)
            or not np.allclose(rows[:, 10:13], goal, atol=TOL, rtol=0)):
        raise ValueError('invalid or misaligned shared detector observations')
    return Observation(np.r_[np.zeros(3), velocity], goal, ids, rows, sizes)


def obstacle_parameters(obs, horizon):
    candidates = []
    for ident, row, radius in zip(obs.ids, obs.rows, obs.radii):
        r, v = row[1:4], row[4:7]
        v2 = float(v @ v)
        t = float(np.clip(-(r @ v) / v2, 0, RANK_WINDOW)) if v2 else 0.
        candidates.append(dict(id=ident, center_m=r.tolist(), relative_velocity_mps=v.tolist(),
                               world_velocity_mps=(v+obs.velocity).tolist(), radius_m=float(radius),
                               min_surface_rank_m=float(np.linalg.norm(r+t*v)-radius-EGO_RADIUS),
                               current_surface_m=float(np.linalg.norm(r)-radius-EGO_RADIUS)))
    candidates.sort(key=lambda row: (row['min_surface_rank_m'], row['current_surface_m'], row['id']))
    nodes = np.zeros((horizon+1, SLOTS, 5))
    t = np.arange(horizon+1)[:, None] * DT
    for i, row in enumerate(candidates[:SLOTS]):
        nodes[:, i, :3] = row['center_m'] + t*np.asarray(row['world_velocity_mps'])
        nodes[:, i, 3] = row['radius_m'] + EGO_RADIUS + SURFACE_CLEARANCE
        nodes[:, i, 4] = 1.
    return candidates, nodes


def check_solution(x0, nodes, x, u):
    active = nodes[1:, :, 4] == 1
    gap = np.linalg.norm(x[1:, None, :3] - nodes[1:, :, :3], axis=2) - nodes[1:, :, 3]
    minimum_gap = float(gap[active].min()) if active.any() else None
    p_defect = x[1:, :3] - x[:-1, :3] - DT*x[:-1, 3:] - 0.5*DT**2*u
    v_defect = x[1:, 3:] - x[:-1, 3:] - DT*u
    return dict(min_predicted_clearance_margin_m=minimum_gap,
                max_clearance_violation_m=max(0., -minimum_gap) if minimum_gap is not None else 0.,
                max_axis_speed_violation_mps=float(max(0., np.abs(x[1:, 3:]).max()-MAX_AXIS_SPEED)),
                max_predicted_speed_mps=float(np.linalg.norm(x[1:, 3:], axis=1).max()),
                max_abs_acceleration_mps2=float(np.abs(u).max()),
                initial_position_error_m=float(np.abs(x[0, :3]-x0[:3]).max()),
                initial_velocity_error_mps=float(np.abs(x[0, 3:]-x0[3:]).max()),
                position_defect_m=float(np.abs(p_defect).max()), velocity_defect_mps=float(np.abs(v_defect).max()))


def bounded_velocity(v):
    # Remove only accepted OCP feasibility/float roundoff; never mask an invalid solve.
    return np.clip(v, -MAX_AXIS_SPEED, MAX_AXIS_SPEED)


def decide(config, obs, solve):
    candidates, nodes = obstacle_parameters(obs, config.horizon)
    start = time.perf_counter()
    status = solve_seconds = x = u = reason = error = None
    try:
        status, solve_seconds, x, u = solve(obs.x0, obs.goal, nodes)
    except Exception as exc:
        reason, error = 'solver_exception', f'{type(exc).__name__}: {exc}'
    elapsed = time.perf_counter() - start
    deadline = max(elapsed, solve_seconds or 0.) > DT
    checks = None
    raw = a0 = x1 = None
    command = np.zeros(3)
    if reason is None:
        if status != 0:
            reason = f'acados_status_{status}'
        elif (x is None or u is None or x.shape != (config.horizon+1, 6)
              or u.shape != (config.horizon, 3) or not np.isfinite(x).all() or not np.isfinite(u).all()):
            reason = 'invalid_solution'
        else:
            checks = check_solution(obs.x0, nodes, x, u)
            a0, x1 = u[0], x[1]
            raw = obs.velocity + DT*a0
            checks['first_velocity_error_mps'] = float(np.abs(raw-x1[3:]).max())
            checks['requested_speed_mps'] = float(np.linalg.norm(raw))
            checks['violated'] = bool(any(checks[k] > TOL for k in (
                'max_clearance_violation_m', 'max_axis_speed_violation_mps', 'initial_position_error_m', 'initial_velocity_error_mps',
                'position_defect_m', 'velocity_defect_mps', 'first_velocity_error_mps'))
                or max(checks['max_predicted_speed_mps'], checks['requested_speed_mps']) > MAX_SPEED+TOL
                or checks['max_abs_acceleration_mps2'] > MAX_ACCEL+TOL
                or np.abs(raw).max() > MAX_AXIS_SPEED+TOL)
            if checks['violated']:
                reason = 'constraint_violation'
            elif deadline:
                reason = 'deadline_exceeded'
            else:
                command = bounded_velocity(raw)
    return dict(arm=BACKEND, backend_requested=BACKEND, backend_actual=BACKEND, native_status=status,
                native_status_name={0: 'success', 1: 'nan_detected', 2: 'maximum_iterations',
                                    3: 'minimum_step', 4: 'qp_failure', 5: 'ready', 6: 'unbounded',
                                    7: 'timeout', 8: 'qp_scaling_bounds', 9: 'infeasible'}.get(status),
                infeasibility=('native_reported' if status == 9 else
                               'uncertified_solver_failure' if status not in (0, None) else None),
                deadline_missed=deadline,
                native_solve_wall_s=solve_seconds, solve_roundtrip_s=elapsed,
                solver_error=error, fallback_reason=reason, fallback_policy='absolute_zero_world_velocity',
                frame='world', command_type='absolute_velocity', dt_s=DT,
                horizon=config.horizon, control_weight=config.weight, events=obs.rows.tolist(),
                x0=obs.x0.tolist(), relative_goal_m=obs.goal.tolist(),
                obstacles=candidates, selected_ids=[row['id'] for row in candidates[:SLOTS]],
                limits=dict(speed_mps=MAX_SPEED, accel_per_axis_mps2=MAX_ACCEL, speed_per_axis_mps=MAX_AXIS_SPEED,
                            surface_clearance_m=SURFACE_CLEARANCE, tolerance=TOL),
                constraints=checks, first_acceleration_mps2=None if a0 is None else a0.tolist(),
                predicted_x1=None if x1 is None else x1.tolist(),
                candidate_command_mps=None if raw is None else raw.tolist(),
                command=command.tolist(), base_velocity=[0., 0., 0.], policy_output=command.tolist(),
                applied_acceleration_override=bool(reason and (np.abs(command-obs.velocity).max() > MAX_ACCEL*DT+TOL)))


def replay_absolute(trace):
    if (trace['command_type'] != 'absolute_velocity' or trace['frame'] != 'world'
            or trace['dt_s'] != DT or trace['base_velocity'] != [0., 0., 0.]):
        raise ValueError('invalid absolute world command trace')
    if trace['fallback_reason'] is not None:
        command = np.zeros(3)
    else:
        v = vector(trace['x0'], 6)[3:] + DT * vector(trace['first_acceleration_mps2'])
        norm = np.linalg.norm(v)
        if norm > MAX_SPEED + TOL or np.abs(v).max() > MAX_AXIS_SPEED + TOL:
            raise ValueError('velocity command exceeds the pinned envelope')
        command = bounded_velocity(v)
    return {'command': command.tolist()}


def execute_absolute(env, trace, *, record=None):
    if (not np.isclose(env.dt, DT, rtol=0, atol=1e-8)
            or not np.isclose(env.world.get_physics_dt(), DT, rtol=0, atol=1e-8)):
        raise ValueError('simulator/controller timestep mismatch; no command applied')
    before = int(env.world.current_time_step_index)
    result = execute(env, trace, replay_absolute, record=record)
    after = int(env.world.current_time_step_index)
    if after != before + 1:
        raise ValueError('expected one physics step after the sole setter call')
    return dict(result, physics_step_before=before, physics_step_after=after)
