"""Generate and compile one pinned ERA acados variant into an exclusive directory."""
import argparse
from importlib import import_module
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np

from adapter import Config, DT, MAX_ACCEL, SLOTS, MAX_AXIS_SPEED
from native import PINS, ARTIFACT_SCHEMA, library_name, sha256

PYTHON_PINS = {'numpy': '1.26.4', 'scipy': '1.13.1', 'casadi': '3.7.2',
               'matplotlib': '3.9.4', 'Cython': '3.0.12', 'deprecated': '1.2.18'}


def ocp_for(config, output, core, tmpl, ca):
    model = tmpl.AcadosModel()
    model.name = config.model
    model.x = x = ca.SX.sym('x', 6)
    model.u = u = ca.SX.sym('u', 3)
    model.p = p = ca.SX.sym('p', SLOTS*5)
    model.disc_dyn_expr = ca.vertcat(x[:3] + DT*x[3:] + (0.5*DT**2)*u, x[3:] + DT*u)
    gaps = []
    for i in range(0, SLOTS*5, 5):
        # Positive means permitted. Inactive rows are strictly interior with zero gradient.
        gaps.append(p[i+4]*(ca.sumsqr(x[:3]-p[i:i+3]) - p[i+3]**2) + (1-p[i+4]))
    model.con_h_expr = model.con_h_expr_e = ca.vertcat(*gaps)
    ocp = tmpl.AcadosOcp()
    ocp.model = model
    ocp.parameter_values = np.zeros(SLOTS*5)
    ocp.constraints.x0 = np.zeros(6)
    ocp.constraints.idxbu = np.arange(3, dtype=int)
    ocp.constraints.lbu = np.full(3, -MAX_ACCEL)
    ocp.constraints.ubu = np.full(3, MAX_ACCEL)
    ocp.constraints.lh = ocp.constraints.lh_e = np.zeros(SLOTS)
    ocp.constraints.uh = ocp.constraints.uh_e = np.full(SLOTS, tmpl.ACADOS_INFTY)
    ocp.constraints.idxbx = ocp.constraints.idxbx_e = np.arange(3, 6, dtype=int)
    ocp.constraints.lbx = ocp.constraints.lbx_e = np.full(3, -MAX_AXIS_SPEED)
    ocp.constraints.ubx = ocp.constraints.ubx_e = np.full(3, MAX_AXIS_SPEED)
    cost = ocp.cost
    cost.cost_type = cost.cost_type_e = 'LINEAR_LS'
    cost.Vx, cost.Vu = np.eye(9)[:, :6], np.eye(9)[:, 6:]
    cost.Vx_e = np.eye(6)
    cost.W = np.diag([15.]*3 + [1.]*3 + [float(config.weight)]*3)
    cost.W_e = np.diag([15.]*3 + [1.]*3)
    cost.yref, cost.yref_e = np.zeros(9), np.zeros(6)
    opts = ocp.solver_options
    opts.tf, opts.N_horizon = config.horizon*DT, config.horizon
    opts.integrator_type = 'DISCRETE'
    opts.nlp_solver_type, opts.nlp_solver_max_iter = 'SQP', 40
    opts.nlp_solver_tol_stat = opts.nlp_solver_tol_eq = opts.nlp_solver_tol_ineq = opts.nlp_solver_tol_comp = 1e-6
    opts.hessian_approx, opts.qp_solver = 'GAUSS_NEWTON', 'PARTIAL_CONDENSING_HPIPM'
    opts.qp_solver_cond_N = min(config.horizon, 10)
    opts.globalization = 'FIXED_STEP'
    ocp.code_gen_options.acados_include_path = str(core/'include')
    ocp.code_gen_options.acados_lib_path = str(core/'lib')
    ocp.code_gen_options.code_export_directory = str(output/'generated')
    ocp.code_gen_options.json_file = str(output/'generated'/'ocp.json')
    return ocp


def command(*args, cwd=None):
    return subprocess.check_output(args, cwd=cwd, text=True).strip()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for path in ('source', 'core', 'renderer', 'out'):
        p.add_argument(f'--{path}', required=True, type=Path)
    p.add_argument('--horizon', required=True, type=int)
    p.add_argument('--weight', required=True)
    p.add_argument('--cc', default='gcc')
    arg = p.parse_args()
    config = Config(arg.horizon, arg.weight)
    source, core, renderer, out = (value.resolve() for value in (arg.source, arg.core, arg.renderer, arg.out))
    repos = dict(acados=source, blasfeo=source/'external/blasfeo', hpipm=source/'external/hpipm')
    for name, repo in repos.items():
        if (command('git', 'rev-parse', 'HEAD', cwd=repo) != PINS[name]
                or command('git', 'status', '--porcelain', '--untracked-files=no', '--ignore-submodules=all', cwd=repo)):
            raise RuntimeError(f'{name} source is modified or differs from its pin')
    if command(str(renderer), '--version') != 't_renderer 0.2.1':
        raise RuntimeError('expected t_renderer 0.2.1')
    sys.path.insert(0, str(source/'interfaces/acados_template'))
    os.environ.update(ACADOS_SOURCE_DIR=str(source), TERA_PATH=str(renderer))
    import acados_template as tmpl
    import casadi as ca
    dependencies = {name: import_module(name).__version__ for name in PYTHON_PINS}
    if dependencies != PYTHON_PINS:
        raise RuntimeError(f'unexpected imported generator dependencies: {dependencies}')
    out.mkdir(exist_ok=False)
    ocp = ocp_for(config, out, core, tmpl, ca)
    tmpl.AcadosOcpSolver.generate(ocp)
    generated = out/'generated'
    (generated/'ocp.json').replace(out/'ocp.json')
    [solver_c] = generated.glob('acados_solver_*.c')
    sources = [solver_c,
               *sorted((generated/f'{config.model}_model').glob('*.c')),
               *sorted((generated/f'{config.model}_constraints').glob('*.c'))]
    core_names = [f'{name}.lib' if os.name == 'nt' else f'lib{name}.a' for name in ('acados','hpipm','blasfeo')]
    archives = [core/'lib'/name for name in core_names]
    library = out/library_name(config)
    flags = ['-O2', '-shared', '-std=c99']
    flags += ['-Wl,--export-all-symbols', '-static-libgcc'] if os.name == 'nt' else ['-fPIC', '-Wl,-Bsymbolic', '-Wl,-z,defs']
    include = core/'include'
    cmd = [arg.cc, *flags, '-o', str(library),
           *(f'-I{path}' for path in (generated, include, include/'blasfeo/include', include/'hpipm/include')),
           *(str(path) for path in sources), *(str(path) for path in archives), '-lm']
    subprocess.run(cmd, check=True)
    manifest = dict(schema=ARTIFACT_SCHEMA, platform=sys.platform, machine=platform.machine(),
                    model=config.model, ocp_symbol=ocp.name, horizon=config.horizon, weight=config.weight, upstream=PINS,
                    library=library.name, library_sha256=sha256(library), ocp_sha256=sha256(out/'ocp.json'),
                    core_archives={name: sha256(path) for name, path in zip(core_names, archives)},
                    compiler=command(arg.cc, '--version').splitlines()[0], compile_flags=flags,
                    python=sys.version, casadi=ca.__version__,
                    python_dependencies=dependencies,
                    template=str(PINS['acados']), renderer=dict(version='0.2.1', sha256=sha256(renderer)),
                    source_sha256={str(path.relative_to(generated)): sha256(path) for path in sources},
                    generator_sha256=sha256(Path(__file__)))
    record = out/'build.json'
    record.write_text(json.dumps(manifest, indent=2, sort_keys=True)+'\n', encoding='ascii')
    print(f'{sha256(record)}  {record}')


if __name__ == '__main__':
    main()
