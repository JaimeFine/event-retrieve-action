"""CPU-only simulator-boundary fixture for the scored CLI."""
from dataclasses import dataclass
from types import SimpleNamespace as NS

import numpy as np
import torch

from _archived import LyapunovStabilizer
from bridge import frozen_digest
from controllers import BCCPU, EraCPU, replay
from episode import run_episode, verify_saved_trace


@dataclass
class Profile:
    active_intruders: int = 1


class Encoder(torch.nn.Module):
    def forward(self, events):
        return torch.tensor([[1., 0.]], device='cpu')


class Policy(torch.nn.Module):
    def predict(self, events):
        return torch.zeros(3, device='cpu')


def controller(arm):
    if arm == 'bc_il':
        return BCCPU(Policy(), {'fixture': 'cpu'})
    latents = torch.stack((torch.linspace(1., 1.6, 7), torch.zeros(7)), dim=1)
    actions = torch.tensor([[2., 0., 0.], [0., 1., 0.], [0., 2., 0.],
                            [0., 3., 0.], [-2., 0., 0.], [0., 4., 0.], [0., 0., 9.]])
    return EraCPU(arm, Encoder(), torch.zeros(2, 2), torch.tensor([[1., 0., 0.], [0., 0., 0.]]),
                  LyapunovStabilizer(2), latents, actions, torch.ones(7), {'fixture': 'cpu'})


def fixture_launch(fault):
    def launch(attempt, arm, case, horizon, reference, source, lock_fd):
        position = np.zeros(3)
        velocity = np.zeros(3)
        intruder_pos = np.array([1., 0., 0.])
        orientation = [1., 0., 0., 0.]
        ego = NS(get_world_pose=lambda: (position, orientation), get_linear_velocity=lambda: velocity,
                 get_angular_velocity=lambda: np.zeros(3))
        intruder = NS(name='static_0', radius=.5, get_state=lambda: (intruder_pos, np.zeros(3)),
                      prim=NS(get_world_pose=lambda: (intruder_pos, orientation),
                              get_linear_velocity=lambda: np.zeros(3), get_angular_velocity=lambda: np.zeros(3)))
        archive = NS(RuleBasedAdversarialSpawner=None, DroneIntruder=type('Drone', (), {}),
                     BirdIntruder=type('Bird', (), {}), SAFETY_THRESHOLD=1., device='cpu')
        world = NS(reset=lambda: None, current_time_step_index=0)
        def step(render):
            world.current_time_step_index += 1
            if arm != 'bc_il':
                position[:] = env.ego_goal
        world.step = step
        env = NS(ego=ego, world=world, ego_start=position.copy(), load_scenario=lambda _: None,
                 manage_intruders=lambda **_: None, intruders=[intruder], active_scenario_intruders=[intruder],
                 intruder_controller=NS(step_count=0, response_gain=.3, separation_gain=.2,
                     bird_wiggle_amp=.1, bird_wiggle_freq=.05, max_speed=4., gamma=.99,
                     _last_metric=0., policy=NS(response_gain=.35, max_delta=1.)),
                 last_difficulty_profile=Profile(), d_threshold=3., dt=.05, num_intruders=1,
                 intruder_retire_distance=12., intruder_retire_below_z=-5.,
                 ego_view=NS(set_linear_velocities=lambda v: velocity.__setitem__(slice(None), v[0])),
                 _extract_proximity_metrics=lambda *args: (1, .1, -.1))
        def detect():
            row = np.concatenate(([2.], intruder_pos - position, -velocity, velocity, env.ego_goal - position))
            return np.array([row], dtype=np.float32), np.array([intruder.radius], dtype=np.float32)
        env.detection = detect
        archive.apply_multiagent_intruder_behavior = lambda *args: None
        snapshots = 0
        def physics():
            nonlocal snapshots
            snapshots += 1
            return dict(dt=.051 if fault == 'mismatch' and arm == 'bc_il' and snapshots == 2 else .05)
        def mark(phase):
            if fault == 'interrupt' and arm == 'plain_latent_1nn' and phase == 'controller and physics loop':
                raise KeyboardInterrupt('injected worker interruption')
        model = controller(arm)
        before = frozen_digest(model)
        result = run_episode(env, archive, model, replay, attempt, case['scenario'], horizon, physics,
                             reference, mark=mark, difficulty=case['difficulty'])
        result['saved_trace_verification'] = verify_saved_trace(attempt.path / 'trace.jsonl', model, replay)
        result['frozen_state_sha256'] = dict(before=before, after=frozen_digest(model))
        attempt.write('episode.json', result)
    return launch
