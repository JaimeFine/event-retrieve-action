"""CPU-only NavRL policy and YAML-initialized release shield. All public vectors are world-frame."""
import hashlib
import os
import subprocess
from pathlib import Path
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / 'upstream/ros1/navigation_runner/scripts/ckpts/navrl_checkpoint.pt'
PIN = '51fa3dbdc6ba89626b5dad3a4638deb53d40aa6f0caa9b289657da4a8e0b60c3'

def array(x, shape):
    x = np.asarray(x, dtype=np.float32)
    if x.shape != shape or not np.isfinite(x).all():
        raise ValueError(f'expected finite {shape}; got {x.shape}')
    return x

def ray_directions(heading):
    h = heading + np.deg2rad(np.arange(36)*10)[:,None]
    v = np.deg2rad([-10.,0.,10.,20.])[None,:]
    return np.stack(np.broadcast_arrays(np.cos(h)*np.cos(v),np.sin(h)*np.cos(v),np.sin(v)), -1).reshape(-1,3)

def basis(direction):
    x = direction.clone(); x[2] = 0
    if x.norm() < 1e-8: raise ValueError('initial goal heading is undefined')
    x = x / x.norm(); z = x.new_tensor([0,0,1]); return torch.stack((x,torch.linalg.cross(z,x),z))

def observation(pos, velocity, goal, direction, rays, tracks):
    p,v,g,d = (torch.from_numpy(array(a,(3,))) for a in (pos,velocity,goal,direction))
    frame = basis(d); delta = g-p
    state = torch.cat((delta/delta.norm().clamp_min(1e-6) @ frame.T,delta[:2].norm()[None],delta[2:],v @ frame.T))[None]
    lidar = (4 - (torch.from_numpy(array(rays,(144,3)))-p).norm(dim=-1).clamp_max(4)).reshape(1,1,36,4)
    dyn = torch.zeros(5,10)
    for i, track in enumerate(tracks[:5]):
        pos_i,vel_i,size = torch.from_numpy(array(track,(3,3)))
        if (size<=0).any(): raise ValueError('track size must be positive; omit empty slots')
        r = pos_i-p
        if size[2]>1: r[2]=0
        local=r@frame.T
        dyn[i]=torch.cat((local/r.norm().clamp_min(1e-6),local[:2].norm()[None],local[2:],vel_i@frame.T,
                          ((size[:2].max()+.6)/.25).ceil().sub(1).clamp(0,3)[None], (size[2]<=1).float()[None]))
    direction2 = d.clone(); direction2[2]=0
    return dict(state=state,lidar=lidar,direction=direction2,dynamic_obstacle=dyn.reshape(1,1,5,10))

def mlp(widths):
    layers=[]
    for a,b in zip(widths,widths[1:]): layers.extend((nn.Linear(a,b),nn.LeakyReLU(),nn.LayerNorm(b)))
    return nn.Sequential(*layers)

class FrozenMean(nn.Module):
    def __init__(self):
        super().__init__()
        if hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()!=PIN: raise ValueError('checkpoint pin mismatch')
        weights=torch.load(CHECKPOINT,weights_only=True,map_location='cpu')
        self.lidar=nn.Sequential(nn.Conv2d(1,4,(5,3),padding=(2,1)),nn.ELU(),nn.Conv2d(4,16,(5,3),stride=(2,1),padding=(2,1)),nn.ELU(),nn.Conv2d(16,16,(5,3),stride=2,padding=(2,1)),nn.ELU(),nn.Flatten(),nn.Linear(288,128),nn.LayerNorm(128))
        self.dynamic=nn.Sequential(nn.Flatten(), mlp([50,128,64])); self.fused=mlp([200,256,256]); self.head=nn.ModuleDict({n:nn.Linear(256,3) for n in ['alpha_layer','beta_layer']})
        for mod,key in [(self.lidar,'feature_extractor.module.0.module.'),(self.dynamic,'feature_extractor.module.1.module.'),(self.fused,'feature_extractor.module.3.module.'),(self.head,'actor.module.0.module.')]:
            mod.load_state_dict({k[len(key):]:v for k,v in weights.items() if k.startswith(key)},strict=True)
        self.requires_grad_(False).eval()

    def forward(self,o):
        # Pinned CatTensors sorts by _sort_keys: CNN, dynamic, nested agents/state.
        f=self.fused(torch.cat((self.lidar(o['lidar']),self.dynamic(o['dynamic_obstacle']),o['state']),-1))
        a,b=[1+nn.functional.softplus(self.head[n](f))+1e-6 for n in ('alpha_layer','beta_layer')]
        return ((2*(a/(a+b))-1) @ basis(o['direction'])).reshape(3)

class NativeShield:
    def __init__(self, executable=None):
        self.exe=Path(executable or ROOT/'build'/('navrl_shield.exe' if os.name=='nt' else 'navrl_shield')).resolve(strict=True)
    def __call__(self,pos,vel,raw,rays,tracks):
        fields=[*pos,*vel,*raw,len(tracks),*np.asarray(tracks).ravel(),*np.asarray(rays).ravel()]
        proc=subprocess.run([str(self.exe)],input=' '.join(map(str,fields)),capture_output=True,text=True,check=True,timeout=5)
        return array([float(n) for n in proc.stdout.split()],(3,))

class NavRL:
    def __init__(self, shield):
        self.shield = shield
        # nn.Linear initialization is immediately overwritten by the release.
        # Do not shift the caller's CPU RNG while constructing the adapter.
        with torch.random.fork_rng(devices=[]):
            self.actor = FrozenMean()

    def state_sha256(self):
        h = hashlib.sha256()
        for key, tensor in sorted(self.actor.state_dict().items()):
            value = tensor.detach().cpu().numpy()
            h.update(f'{key}:{value.dtype.str}:{value.shape}\n'.encode('ascii'))
            h.update(value.tobytes(order='C'))
        return h.hexdigest()

    @torch.inference_mode()
    def decide(self, pos, velocity, goal, direction, rays, tracks):
        tracks = list(tracks)[:5]
        obs = observation(pos, velocity, goal, direction, rays, tracks)
        delta = array(goal, (3,)) - array(pos, (3,))
        distance = np.linalg.norm(delta)
        if not distance:
            return dict(branch='at_goal', raw_world=[0., 0., 0.], shielded_world=None,
                        command=[0., 0., 0.], shield_status='not_requested_at_goal',
                        shield_error=None, checkpoint_sha256=PIN)
        lidar = obs['lidar']
        actor = bool((lidar[:, :, :9, 1:] >= .2).any() or (lidar[:, :, -9:, 1:] >= .2).any()
                     or obs['dynamic_obstacle'].any())
        raw = array(self.actor(obs).numpy() if actor else delta/distance, (3,))
        try:
            shielded = array(self.shield(pos, velocity, raw, rays, tracks), (3,))
            status, error = 'ok', None
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            shielded, status, error = None, 'error', str(exc)
        final = np.zeros(3, dtype=np.float32) if shielded is None else shielded.copy()
        if distance <= .3:
            final *= 0
        elif distance <= 3 and np.linalg.norm(final) > 0:
            final *= .5/np.linalg.norm(final)
        return dict(branch='actor' if actor else 'clear', raw_world=raw.tolist(),
                    shielded_world=None if shielded is None else shielded.tolist(), command=final.tolist(),
                    shield_status=status, shield_error=error, checkpoint_sha256=PIN)
