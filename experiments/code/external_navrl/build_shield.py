"""Compile the pinned ROS callback without ROS; record inputs and deterministic repairs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parent
UPSTREAM = ROOT / 'upstream'
BUILD = ROOT / 'build'
COMMIT = '3725bcc2e7c1be4ecf1455d922299ae85042603a'
CALLBACK = 'ros1/navigation_runner/include/navigation_runner/safeAction.cpp'
DBSCAN = 'upstream/ros1/onboard_detector/include/onboard_detector/dbscan.cpp'
REPAIR = 'yaml-intended-parameters+inVO-entry-false-v1'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_upstream():
    for name, pin in json.loads((ROOT / 'upstream_pins.json').read_bytes()).items():
        if sha(UPSTREAM / name) != pin:
            raise ValueError(f'upstream file changed: {name}')


def msvc_env(env):
    if env.get('VCToolsInstallDir') and env.get('INCLUDE'):
        return env
    vswhere = (Path(env.get('ProgramFiles(x86)', 'C:/Program Files (x86)')) /
               'Microsoft Visual Studio/Installer/vswhere.exe')
    if not vswhere.is_file():
        raise RuntimeError('MSVC not detected: open an x64 Native Tools prompt or install MSVC + SDK')
    vs = subprocess.check_output([str(vswhere), '-latest', '-products', '*', '-requires',
                                  'Microsoft.VisualStudio.Component.VC.Tools.x86.x64',
                                  '-property', 'installationPath'], env=env, text=True).strip()
    vcvars = Path(vs) / 'VC/Auxiliary/Build/vcvars64.bat'
    if not vcvars.is_file():
        raise RuntimeError(f'x64 MSVC environment script not found: {vcvars}')
    env["NAVRL_VCVARS64"] = str(vcvars)
    command = 'call "%NAVRL_VCVARS64%" >nul && set'
    result = subprocess.check_output(f'"{env.get("COMSPEC", "cmd.exe")}" /d /s /c "{command}"',
                                     env=env, cwd=ROOT, text=True, errors='replace')
    return dict(row.split('=', 1) for row in result.splitlines() if '=' in row and not row.startswith('='))


def generate():
    text = (UPSTREAM / CALLBACK).read_text(encoding='utf-8')
    ranges = [('Plane Agent::getORCAPlane', 'bool Agent::getSafeActionMap'),
              ('bool Agent::getSafeAction(', 'void Agent::staticObsVisCallback')]
    body = '\n'.join(text[text.index(a):text.index(b)] for a, b in ranges)
    marker = 'const double invTimeHorizon ='
    if body.count(marker) != 1:
        raise ValueError('unexpected getORCAPlane body; refusing to patch')
    inc = BUILD / 'upstream_callbacks.inc'
    inc.write_bytes(body.replace(marker, 'inVO = false; // deterministic flag initialization\n\t\t' + marker).encode('utf-8'))
    return inc


def build(eigen):
    BUILD.mkdir(exist_ok=True)
    if not BUILD.resolve().is_relative_to(ROOT):
        raise ValueError('build directory must stay under external_navrl')
    eigen = (ROOT / eigen).resolve(strict=True)
    if not (eigen / 'Eigen/Core').is_file():
        raise ValueError(f'Eigen include root must contain Eigen/Core: {eigen}')
    verify_upstream()
    inc = generate()
    env = dict(os.environ, TMP=str(BUILD), TEMP=str(BUILD), TMPDIR=str(BUILD))
    dirs = ['build', str(eigen), 'upstream/ros1/navigation_runner/include', 'upstream/ros1/onboard_detector/include']
    sources = ['shield_cli.cpp', DBSCAN]
    out = 'build/navrl_shield' + ('.exe' if os.name == 'nt' else '')
    if os.name == 'nt':
        env = msvc_env(env)
        env = {k.upper(): v for k, v in env.items()}
        compiler = shutil.which('cl.exe', path=env.get('PATH'))
        if not compiler:
            raise RuntimeError('vcvars64 ran but cl.exe is absent')
        # Avoid hidden options from a developer prompt. /Brepro is a linker switch.
        for key in ('CL', '_CL_', 'LINK', '_LINK_'):
            env.pop(key, None)
        cmd = [compiler, '/nologo', '/std:c++17', '/permissive-', '/EHsc', '/O2']
        cmd += ['/I' + d for d in dirs] + sources + ['/Fobuild\\', '/Fe' + out, '/link', '/Brepro']
    else:
        compiler = shutil.which('g++')
        if not compiler:
            raise RuntimeError('g++ not found')
        cmd = [compiler, '-std=c++17', '-O2'] + ['-I' + d for d in dirs] + sources + ['-o', out]
    subprocess.run(cmd, cwd=ROOT, check=True, env=env)
    eigen_files = sorted((eigen / 'Eigen').rglob('*'))
    eigen_pins = {p.relative_to(eigen).as_posix(): sha(p) for p in eigen_files if p.is_file()}
    receipt = dict(commit=COMMIT, repair=REPAIR, transport='native callback over subprocess, not ROS',
                   argv=cmd, compiler_sha256=sha(Path(compiler)),
                   toolset=env.get('VCTOOLSVERSION'), windows_sdk=env.get('WINDOWSSDKVERSION'),
                   eigen_tree_sha256=hashlib.sha256(json.dumps(eigen_pins, sort_keys=True).encode()).hexdigest(),
                   inputs_sha256={n: sha(ROOT / n) for n in [*sources, 'build_shield.py', 'upstream_pins.json']},
                   generated_callback_sha256=sha(inc), executable=out, executable_sha256=sha(ROOT / out))
    (BUILD / 'shield_build.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    print(out, receipt['executable_sha256'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--eigen', default='build/eigen', help='absolute or external_navrl-relative Eigen include root')
    build(parser.parse_args().eigen)
