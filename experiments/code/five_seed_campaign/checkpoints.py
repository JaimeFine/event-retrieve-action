"""Atomic checkpoint generations on the campaign data volume."""
import os
import re
from pathlib import Path
import uuid

from campaign import Refusal, need, put, read, sha, syncdir


class Checkpoints:
    def __init__(self, root, binding):
        self.root = root
        self.binding = binding
        root.mkdir(exist_ok=True)
        need(root.resolve()==root, 'aliased checkpoint directory')

    def entries(self):
        generations = []
        for pointer in sorted(self.root.glob('*.json')):
            row = read(pointer)
            need(row['binding']==self.binding, f'checkpoint identity mismatch: {pointer}')
            n, name = row['step'], row['file']
            need(type(n) is int and n>=1 and re.fullmatch(r'payload-[a-f0-9]{32}\.pt',name) and
                 pointer.name==f'step-{n:04d}.json', f'invalid checkpoint pointer: {pointer}')
            generations.append(row)
        return generations

    def latest(self):
        generations=self.entries()
        if not generations: return None
        row=generations[-1]
        p=self.root/row['file']
        need(p.is_file() and not p.is_symlink() and sha(p)==row['sha256'],'latest committed checkpoint hash mismatch')
        return row['step'],p

    def save(self, step, writer, *, prune=True):
        generations=self.entries()
        need(not generations or step>generations[-1]['step'],'checkpoint step must advance')
        target=self.root/f'payload-{uuid.uuid4().hex}.pt'
        with target.open('xb') as stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        put(self.root/f'step-{step:04d}.json', dict(binding=self.binding,step=step,file=target.name,sha256=sha(target)))
        if prune:
            # Keep the current and previous valid generation. Partial payloads remain evidence.
            for old in generations[:-1]:
                (self.root/old['file']).unlink(missing_ok=True)
            syncdir(self.root)


def snapshot_rng(device):
    import numpy as np
    import random
    import torch
    kind,keys,pos,has,cached=np.random.get_state()
    return dict(py=random.getstate(),np=(kind,keys.tolist(),pos,has,cached),torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if device.type=='cuda' else [])


def restore_rng(state):
    import numpy as np
    import random
    import torch
    random.setstate(state['py'])
    kind,keys,pos,has,cached=state['np']
    np.random.set_state((kind,np.array(keys,dtype='uint32'),pos,has,cached))
    torch.set_rng_state(state['torch'])
    if state['cuda']: torch.cuda.set_rng_state_all(state['cuda'])
