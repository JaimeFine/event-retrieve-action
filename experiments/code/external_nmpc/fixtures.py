"""Synthetic one-step actuator and disjoint native CPU observations (no Isaac)."""
import numpy as np
from adapter import DT, observe


class CpuEnv:
    def __init__(self, velocity):
        self.ego = self.ego_view = self.world = self
        self.dt = DT
        self.current_time_step_index = self.setters = 0
        self.velocity = np.array(velocity)
        self.position = np.zeros(3)

    def get_physics_dt(self):
        return DT

    def get_linear_velocity(self):
        return self.velocity.copy()

    def set_linear_velocities(self, payload):
        assert payload.shape == (1, 3) and payload.dtype == np.float32
        self.setters += 1
        self.velocity = payload[0].copy()

    def step(self, *, render):
        assert not render
        self.current_time_step_index += 1
        self.position += self.dt*self.velocity


def sample(velocity, goal, center, obstacle_velocity, ident):
    row = [0, *center, *np.subtract(obstacle_velocity, velocity), *velocity, *goal]
    return observe([row], [0.25], [ident], [0, 0, 0], velocity, goal)


def cases():
    return {
        'approach': sample([1., 0, 0], [12., 0, 0], [2.9, .65, 0], [-.5, 0, 0], 'incoming'),
        'crossing': sample([1.25, 0, 0], [6., 0, 0], [2.1, 2., 0], [0, -1.65, 0], 'crossing'),
        'braking': sample([2.9, 0, 0], [.1, 0, 0], [-2.8, 0, 0], [0, 0, 0], 'stationary'),
        'infeasible': sample([2., 0, 0], [8., 0, 0], [.15, .01, 0], [2., 0, 0], 'overlap'),
    }
