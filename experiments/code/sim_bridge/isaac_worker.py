"""Linux Isaac child for one declared unscored arm and scenario."""
import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path
import sys
import time
import traceback

START = time.perf_counter()
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'heldout_eval'))


def _physics_defaults(world):
    import omni.usd
    from pxr import UsdGeom, UsdPhysics
    stage = omni.usd.get_context().get_stage()
    scenes = []
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Scene):
            scene = UsdPhysics.Scene(prim)
            fields = {}
            for attr in prim.GetAttributes():
                key = attr.GetName()
                if key.startswith(('physics:', 'physxScene:')):
                    val = attr.Get()
                    if val is not None:
                        if isinstance(val, float) and math.isinf(val):
                            val = {"usd_float": "-inf" if val < 0 else "+inf"}
                        fields[key] = val if isinstance(val, (int, float, bool, str, dict)) else str(val)
            scenes.append({'path': str(prim.GetPath()), 'settings': fields})
    if len(scenes) != 1:
        raise RuntimeError('expected exactly one configured USD physics scene')
    return dict(dt_s=float(world.get_physics_dt()), meters_per_unit=UsdGeom.GetStageMetersPerUnit(stage),
                up_axis=str(UsdGeom.GetStageUpAxis(stage)), scenes=scenes,
                world_backend=str(world.backend), world_device=str(world.device), render_each_step=False)


@contextmanager
def _shutdown_safe(attempt, close, get_phase):
    try:
        yield
    except BaseException as exc:
        phase = get_phase()
        detail = traceback.format_exc()
        print(f'ERA worker failed during {phase}:\n{detail}', file=sys.stderr, flush=True)
        attempt.write('worker_failure.json', dict(phase=phase, type=type(exc).__name__,
                                                  message=str(exc), traceback=detail))
        raise
    finally:
        close()


def main(resolve_difficulty=None):
    import harness
    from bridge import Attempt, frozen_digest, smoke_difficulty
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--attempt', type=Path, required=True)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--archive', type=Path, required=True)
    p.add_argument('--arm', choices=harness.ARMS, required=True)
    p.add_argument('--scenario', type=int, required=True)
    p.add_argument('--steps', type=int, required=True)
    p.add_argument('--reference', required=True)
    args = p.parse_args()
    difficulty = (resolve_difficulty or smoke_difficulty)(args.scenario)
    if not 1 <= args.steps <= 2000:
        p.error('expected 1–2000 smoke steps')
    if args.attempt.resolve(strict=True) != Path.cwd() or args.attempt != Path.cwd():
        p.error('worker must be started inside its exclusive attempt directory')
    attempt = Attempt(args.attempt)
    runtime = Attempt.create(attempt.path, 'kit').path
    harness.ARCHIVE = args.archive.resolve(strict=True)
    from isaacsim import SimulationApp
    app = SimulationApp({'headless': True, 'extra_args': ['--portable', '--portable-root', str(runtime),
                                                         '--allow-root',
                                                         '--/exts/omni.kit.viewport.window/startup/disableWindowOnLoad=true',
                                                         '--/rtx/hydra/mdlMaterialWarmup=false',
                                                         f'--/log/file={runtime / "kit.log"}']})
    startup = time.perf_counter() - START
    phase = 'archived imports'

    def mark(stage):
        nonlocal phase
        phase = stage
        print(f'ERA worker phase: {stage}', flush=True)

    with _shutdown_safe(attempt, app.close, lambda: phase):
        mark(phase)
        sys.path.insert(0, str(args.source / 'scripts'))
        from _bootstrap import ensure_local_package
        ensure_local_package()
        from bruce_code.sim_shared import environment as archive
        if Path(archive.__file__).resolve() != args.source / 'sim_shared/environment.py':
            raise RuntimeError('unexpected archived ERA source module')
        import numpy as np
        import torch
        import omni.kit.app
        from controllers import replay
        from episode import run_episode, verify_saved_trace

        clock = time.perf_counter()
        mark('frozen model load')
        model = harness.load_arm(args.arm)
        load_s = time.perf_counter() - clock
        before = frozen_digest(model)
        clock = time.perf_counter()
        mark('world setup')
        env = archive.SharedIsaacEnvironment(agent=None, seed=args.scenario, difficulty_mode='fixed',
                                             difficulty_level=difficulty)
        env.setup_environment()
        # Initialize views before the archived load_scenario -> reset ordering.
        env.world.reset()
        setup_s = time.perf_counter() - clock
        result = run_episode(env, archive, model, replay, attempt, args.scenario, args.steps,
                             lambda: _physics_defaults(env.world), json.loads(args.reference), mark=mark, difficulty=difficulty)
        mark('saved trace verification')
        verifying = time.perf_counter()
        check = verify_saved_trace(attempt.path / 'trace.jsonl', model, replay)
        result['saved_trace_verification'] = check
        counters = [check[k] for k in ('frames', 'decisions', 'warnings', 'collisions')]
        if counters != [result[k] for k in ('frames', 'decision_count', 'warning_count', 'collision_count')]:
            raise ValueError('saved trace counters differ from episode export')
        after = frozen_digest(model)
        if before != after:
            raise ValueError('frozen controller or bank changed during episode')
        result['frozen_state_sha256'] = {'before': before, 'after': after}
        result['timing']['verification_seconds'] = time.perf_counter() - verifying
        kit_app = omni.kit.app.get_app()
        result['runtime'] = dict(kit_build=getattr(kit_app, 'get_build_version', lambda: None)(),
                                 torch_visible_gpu=(torch.cuda.get_device_name() if torch.cuda.is_available() else None),
                                 python=sys.version, executable=sys.executable, numpy=np.__version__,
                                 torch=torch.__version__, torch_cuda_build=torch.version.cuda,
                                 simulator_observation_device=str(archive.device), controller_device='cpu')
        result['timing'].update(startup_seconds=startup, model_load_seconds=load_s,
                                world_setup_seconds=setup_s)
        attempt.write('episode.json', result)


if __name__ == '__main__':
    main()
