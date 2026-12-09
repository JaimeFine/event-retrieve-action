"""One-seed pilot plumbing. Does not modify the archive, checkout, or scored harness."""
from __future__ import annotations

import ast
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import time
import zipfile

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
PROTOCOL = json.loads((HERE / 'protocol.json').read_text(encoding='utf-8-sig'))
ZIP_MEMBER = PROTOCOL['demonstration_member']
DEMO_SHA = PROTOCOL['demonstration_sha256']
ARCHIVE_SHA = PROTOCOL['archive_sha256']
PRETRAIN = ('EventEncoder', 'KnowledgeBank', 'LyapunovStabilizer', 'EventCentricAgent',
            'collate_events', 'generate_synthetic_next_state', 'pretrain_encoder', 'build_memory', 'save_model')
BC_MEMBERS = ('__init__.py', 'scripts/_bootstrap.py', 'config.py', 'dataset.py', 'schemas.py', 'encoder.py',
              'losses.py', 'methods/bc/core.py')
TRAIN_FILES = {
    'macro.py', 'agents/__init__.py', 'agents/agent.py', 'agents/bank.py', 'agents/encoder.py',
    'agents/stabilizer.py', 'challenger/__init__.py', 'challenger/core.py', 'challenger/situation.py',
    'challenger/velocity.py', 'intruders/__init__.py', 'intruders/base.py', 'intruders/bird.py',
    'intruders/drone.py', 'intruders/policy.py', 'intruders/static.py', 'trainer/__init__.py',
    'trainer/spawner.py', 'trainer/train.py', 'main.py',
}
BC_CONTRACTS = ('legacy-add-base', 'direct-full-velocity')


def shabytes(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def dump(path, obj):
    path = Path(path)
    with path.open('x', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def stage(archive, out):
    """Read explicit members only; archive hash binds every source byte."""
    if sha(archive) != ARCHIVE_SHA:
        raise ValueError('archive SHA-256 mismatch')
    sys.path[:0] = [str(CODE / 'sim_bridge'), str(CODE / 'heldout_eval')]
    from smoke import SOURCE_MEMBERS
    names = set(BC_MEMBERS) | set(SOURCE_MEMBERS) | {'b_pretrain.py'}
    names |= {'era_framework/' + x for x in TRAIN_FILES}
    names.add(ZIP_MEMBER.removeprefix('project/src/'))
    pins = {}
    with zipfile.ZipFile(archive) as z:
        for name in sorted(names):
            member = 'project/src/' + name
            if z.namelist().count(member) != 1:
                raise ValueError('missing or duplicate member: ' + member)
            data = z.read(member)
            actual = shabytes(data)
            if member == ZIP_MEMBER and actual != DEMO_SHA:
                raise ValueError('demonstration SHA-256 mismatch')
            dest = out / name
            dest.parent.mkdir(exist_ok=True, parents=True)
            with dest.open('xb') as f:
                f.write(data)
            pins[name] = actual
    return pins


def verify_stage(root, pins):
    for name, expect in pins.items():
        if sha(root / name) != expect:
            raise ValueError(f'staged source changed: {name}')


def seed_all(device):
    import numpy as np
    import torch
    seed = PROTOCOL['training_seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(1)


def torch_device(name):
    import torch
    d = torch.device(name)
    if d.type == 'cuda' and (not torch.cuda.is_available() or torch.cuda.device_count() != 1):
        raise RuntimeError('explicit CUDA training requires exactly one visible GPU')
    if d.type not in ('cpu', 'cuda'):
        raise ValueError('unsupported training device')
    return d


def sync(device):
    if device.type == 'cuda':
        import torch
        torch.cuda.synchronize(device)


def dataset(src):
    import torch
    p = src / 'artifacts/expert_dataset.pt'
    if sha(p) != DEMO_SHA:
        raise ValueError('wrong demonstration file')
    rows = torch.load(p, map_location='cpu', weights_only=True)
    if len(rows) != 27075:
        raise ValueError('unexpected demonstration count')
    for event, action in rows:
        if (event.ndim != 2 or event.shape[1] != 13 or not len(event) or action.shape != (3,)
                or not torch.isfinite(event).all() or not torch.isfinite(action).all()):
            raise ValueError('invalid archived demonstration shape/values')
    return rows


def model_hash(module):
    h = hashlib.sha256()
    for k, t in sorted(module.state_dict().items()):
        a = t.detach().cpu().contiguous().numpy()
        h.update(json.dumps([k, str(a.dtype), a.shape]).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def pretraining_namespace(path, device):
    """Compile only the exact archived non-Isaac definitions, at original line numbers."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.nn.utils.rnn import pad_sequence
    from torch.utils.data import DataLoader
    tree = ast.parse(path.read_bytes(), filename=str(path))
    defs = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in PRETRAIN]
    if tuple(node.name for node in defs) != PRETRAIN:
        raise ValueError('unexpected archived pretrainer definitions')
    namespace = dict(torch=torch, nn=nn, F=F, DataLoader=DataLoader, pad_sequence=pad_sequence, device=device)
    exec(compile(ast.Module(body=defs, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace


def checkpoint_absent(path):
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)


def approval(path):
    """Separate author choice, explicit on-disk evidence for a supervised launch."""
    a = read(path)
    if (set(a) != {'bc_contract','authorization_reference','protocol_sha256'}
            or a['bc_contract'] not in BC_CONTRACTS
            or not isinstance(a['authorization_reference'], str) or not a['authorization_reference'].strip()
            or a['protocol_sha256'] != sha(HERE / 'protocol.json')):
        raise ValueError('BC training requires the explicit author command-contract decision for this protocol')
    return a


def bootstrap(src):
    sys.path.insert(0, str(src / 'scripts'))
    from _bootstrap import ensure_local_package
    ensure_local_package()
    if Path(sys.modules['bruce_code'].__file__).resolve().parent != src:
        raise RuntimeError('unexpected bruce_code source tree')


def profile(device):
    import numpy as np
    import torch
    return dict(device=str(device), torch=torch.__version__, numpy=np.__version__, python=sys.version,
                cuda_build=torch.version.cuda, gpu=torch.cuda.get_device_name() if device.type == 'cuda' else None,
                torch_threads=torch.get_num_threads())


def kit_app(out):
    from isaacsim import SimulationApp
    root = out / 'kit'
    root.mkdir()
    return SimulationApp({'headless': True, 'extra_args': ['--portable', '--portable-root', str(root),
            '--allow-root', '--/exts/omni.kit.viewport.window/startup/disableWindowOnLoad=true',
            '--/rtx/hydra/mdlMaterialWarmup=false', f'--/log/file={root / "kit.log"}']})
