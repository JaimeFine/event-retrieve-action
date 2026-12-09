"""Minimal load-only binding to the pinned generated acados C ABI."""
import ctypes as ct
import hashlib
import json
import platform
from pathlib import Path
import sys
import time

import numpy as np

from adapter import DT, MAX_AXIS_SPEED, SLOTS

PINS = {'acados': 'de42a54bf31d95bcea907ebc280b6ec678c7bd36',
        'blasfeo': '0a3df8683c6bf9d98168d616e0c5d05938c9d51c',
        'hpipm': 'bad1123a96136fce3cdd8bbcbe24b853d012b840'}
ARTIFACT_SCHEMA = 'era-native-acados-build-v1'


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def library_name(config):
    suffix = '.dll' if sys.platform == 'win32' else '.so'
    return f'era_dyn_h{config.horizon}_r{config.weight[-1]}{suffix}'


def identity(config, artifact, expected):
    try:
        root = Path(artifact).resolve(strict=True)
        record = root/'build.json'
        if sha256(record) != expected:
            raise ValueError('build manifest hash mismatch')
        data = json.loads(record.read_bytes())
        required = dict(schema=ARTIFACT_SCHEMA, platform=sys.platform, machine=platform.machine(),
                        model=config.model, horizon=config.horizon, weight=config.weight,
                        library=library_name(config), upstream=PINS)
        if any(data.get(k) != v for k, v in required.items()):
            raise ValueError('build manifest does not match platform, pins or configuration')
        for name, field in ((data['library'], 'library_sha256'), ('ocp.json', 'ocp_sha256')):
            target = root/name
            if target.resolve(strict=True) != target or sha256(target) != data[field]:
                raise ValueError(f'hash or path mismatch for {name}')
        return root/data['library'], dict(data, manifest_sha256=expected)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise RuntimeError(f'native acados solver unavailable: {exc}') from exc


ptr, cint, text = ct.c_void_p, ct.c_int, ct.c_char_p


class NativeSolver:
    def __init__(self, config, artifact, expected):
        self.config = config
        self.capsule = None
        self.created = False
        path, self.identity = identity(config, artifact, expected)
        try:
            self.lib = ct.CDLL(str(path))
            self._bind()
            self.capsule = self._create_capsule()
            if not self.capsule or self._create(self.capsule) != 0:
                raise RuntimeError('native capsule initialization failed')
            self.created = True
            self.handles = [get(self.capsule) for get in self._handles]
            if not all(self.handles):
                raise RuntimeError('native capsule returned null solver state')
        except (OSError, AttributeError, RuntimeError) as exc:
            self.close()
            raise RuntimeError(f'native acados solver load failed for {path}: {exc}') from exc

    def _bind(self):
        def bind(name, result, *args):
            function = getattr(self.lib, name)
            function.argtypes, function.restype = args, result
            return function

        prefix = self.identity['ocp_symbol'] + '_acados_'
        self._create_capsule = bind(prefix+'create_capsule', ptr)
        self._free_capsule = bind(prefix+'free_capsule', cint, ptr)
        self._create = bind(prefix+'create', cint, ptr)
        self._free = bind(prefix+'free', cint, ptr)
        self._solve = bind(prefix+'solve', cint, ptr)
        self._reset = bind(prefix+'reset', cint, ptr, cint, cint, cint, cint)
        self._params = bind(prefix+'update_params', cint, ptr, cint, ptr, cint)
        self._handles = [bind(prefix+'get_nlp_'+field, ptr, ptr) for field in ('config','dims','in','out')]
        self._bound = bind('ocp_nlp_constraints_model_set', cint, ptr, ptr, ptr, ptr, cint, text, ptr)
        self._cost = bind('ocp_nlp_cost_model_set', cint, ptr, ptr, ptr, cint, text, ptr)
        self._seed = bind('ocp_nlp_out_set', None, ptr, ptr, ptr, ptr, cint, text, ptr)
        self._read = bind('ocp_nlp_out_get', None, ptr, ptr, ptr, cint, text, ptr)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        if self.capsule:
            if self.created:
                self._free(self.capsule)
            self._free_capsule(self.capsule)
            self.capsule = None

    def solve(self, x0, goal, nodes):
        if not self.capsule:
            raise RuntimeError('native capsule is closed')
        n = self.config.horizon
        if any(a.shape != shape or a.dtype != np.float64 or not a.flags.c_contiguous or not np.isfinite(a).all()
               for a, shape in ((x0, (6,)), (goal, (3,)), (nodes, (n+1, SLOTS, 5)))):
            raise ValueError('invalid native input buffer')
        cfg, dims, inp, out = self.handles
        if self._reset(self.capsule, 1, 1, 0, 0) != 0:
            raise RuntimeError('native reset failed')
        for field in (b'lbx', b'ubx'):
            if self._bound(cfg, dims, inp, out, 0, field, x0.ctypes.data) != 0:
                raise RuntimeError('native initial state update failed')
        reference = np.r_[goal, np.zeros(6)]
        seed_v = np.clip(x0[3:], -MAX_AXIS_SPEED, MAX_AXIS_SPEED)
        for stage in range(n+1):
            if self._params(self.capsule, stage, nodes[stage].ctypes.data, SLOTS*5) != 0:
                raise RuntimeError('native obstacle parameter update failed')
            if self._cost(cfg, dims, inp, stage, b'yref', reference.ctypes.data) != 0:
                raise RuntimeError('native goal reference update failed')
            seed = x0 if stage == 0 else np.r_[stage*DT*seed_v, seed_v]
            self._seed(cfg, dims, out, inp, stage, b'x', seed.ctypes.data)
        started = time.perf_counter()
        status = self._solve(self.capsule)
        wall = time.perf_counter() - started
        if status != 0:
            return status, wall, None, None
        x, u = np.zeros((n+1, 6)), np.zeros((n, 3))
        for stage in range(n+1):
            self._read(cfg, dims, out, stage, b'x', x[stage].ctypes.data)
            if stage < n:
                self._read(cfg, dims, out, stage, b'u', u[stage].ctypes.data)
        return status, wall, x, u
