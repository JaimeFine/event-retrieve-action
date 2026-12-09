"""Run fixed CPU-only native fixtures; persist raw trace and actuator evidence."""
import argparse
from pathlib import Path

import numpy as np

from adapter import Config, DT, MAX_ACCEL, MAX_AXIS_SPEED, MAX_SPEED, TOL, decide, execute_absolute, observe
from bridge import Attempt
from fixtures import CpuEnv, cases
from native import NativeSolver


def verify(config, solver, output):
    rows = {}
    for name, sample in cases().items():
        trace = decide(config, sample, solver.solve)
        env = CpuEnv(sample.velocity)
        actuator = execute_absolute(env, trace)
        errors = []
        command = np.array(trace['command'])
        if env.setters != 1 or env.current_time_step_index != 1:
            errors.append('expected one setter and one physics step')
        if not np.allclose(actuator['post_physics_velocity'], command, atol=TOL, rtol=0):
            errors.append('wrong post-physics velocity')
        if not np.allclose(env.position, command*DT, atol=TOL, rtol=0):
            errors.append('wrong velocity-hold CPU displacement')
        if name == 'infeasible':
            if trace['native_status'] in (0, None) or command.any() or not trace['fallback_reason']:
                errors.append('expected a native nonzero status and applied absolute hover')
            k1_radius = trace['obstacles'][0]['radius_m'] + 1.25
            obstacle_k1 = (np.array(trace['obstacles'][0]['center_m'])
                           + DT*np.array(trace['obstacles'][0]['world_velocity_mps']))
            separation_upper = np.linalg.norm(DT*sample.velocity-obstacle_k1) + 0.5*DT**2*np.sqrt(3)*MAX_ACCEL
            if not separation_upper < k1_radius:
                errors.append('failure fixture is not geometrically infeasible at the first node')
            trace['infeasibility_certificate_fixture_only'] = dict(
                first_node_separation_upper_m=float(separation_upper), required_m=k1_radius)
        elif trace['fallback_reason'] or trace['native_status'] != 0:
            errors.append('normal fixture did not accept a native result')
        else:
            accel = np.array(trace['first_acceleration_mps2'])
            expected = sample.velocity + DT*accel
            pos = DT*sample.velocity + 0.5*DT**2*accel
            if (np.abs(accel).max() > MAX_ACCEL+TOL or np.linalg.norm(command) > MAX_SPEED+TOL
                    or not np.allclose(trace['predicted_x1'], np.r_[pos, expected], atol=TOL, rtol=0)
                    or not np.allclose(command, expected, atol=TOL, rtol=0)):
                errors.append('first-step dynamics or bounds failed')
            sign = {'approach': 1, 'crossing': None, 'braking': -1}[name]
            if sign is not None and sign*accel[0] <= 0:
                errors.append('unexpected first acceleration sign')
            if name == 'crossing' and abs(accel[1]) <= TOL:
                errors.append('crossing fixture did not produce a lateral response')
        rows[name] = dict(trace=trace, actuator=actuator, cpu_position_m=env.position.tolist(),
                          setter_calls=env.setters, passed=not errors, errors=errors)
    # This is an engineering stress regression with no archive seeds or obstacles.
    clear_env = CpuEnv([0., 0., 0.])
    clear_path = []
    for index in range(100):
        obs = observe(None, None, [], clear_env.position, clear_env.velocity, [98., 18., 5.])
        trace = decide(config, obs, solver.solve)
        execute_absolute(clear_env, trace)
        clear_path.append(dict(step=index, status=trace['native_status'], fallback=trace['fallback_reason'],
                               native_solve_wall_s=trace['native_solve_wall_s'],
                               requested_speed_mps=float(np.linalg.norm(trace['command']))))
    n_fallback = sum(row['fallback'] is not None for row in clear_path)
    clear_ok = bool(n_fallback <= 5 and clear_env.position[0] > .85*100*DT*MAX_AXIS_SPEED and clear_env.setters == 100
                and clear_env.current_time_step_index == 100
                and max(row['requested_speed_mps'] for row in clear_path) <= MAX_SPEED+TOL)
    payload = dict(native_identity=solver.identity, actuator='CPU absolute velocity-hold test double; not Isaac',
                   cases=rows, clear_path=dict(passed=clear_ok, frames=clear_path, fallback_count=n_fallback,
                   setter_calls=clear_env.setters, final_position_m=clear_env.position.tolist()),
                   passed=clear_ok and all(row['passed'] for row in rows.values()))
    output.write('cpu_verification.json', payload)
    for name, row in rows.items():
        trace = row['trace']
        print(name, 'PASS' if row['passed'] else 'FAIL', 'status', trace['native_status'],
              'u0', trace['first_acceleration_mps2'], 'command', trace['command'],
              'fallback', trace['fallback_reason'], *row['errors'])
    print('clear_path', 'PASS' if clear_ok else 'FAIL', 'fallbacks', n_fallback, '/ 100', 'position', clear_env.position.tolist())
    if not payload['passed']:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifact', type=Path, required=True)
    parser.add_argument('--build-sha256', required=True)
    parser.add_argument('--horizon', type=int, required=True)
    parser.add_argument('--weight', required=True)
    parser.add_argument('--out', type=Path, required=True, help='new evidence directory; parent must exist')
    args = parser.parse_args()
    config = Config(args.horizon, args.weight)
    output = Attempt.create(args.out.absolute().parent, args.out.name)
    with NativeSolver(config, args.artifact, args.build_sha256) as solver:
        verify(config, solver, output)


if __name__ == '__main__':
    main()
