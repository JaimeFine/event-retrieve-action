"""Frozen CPU inference and replay for the four explicitly named core arms."""
import io

import numpy as np
import torch

from _archived import (ERAEncoder, LyapunovStabilizer, ModelConfig, BehavioralCloningPolicy,
                       clustered_bayesian_selection)
from harness import ARMS, ASSETS

K = 5
EVENT_DIM = 13
TRACE_SCHEMA = 'era-cpu-decision-v1'


def _cpu(value):
    if isinstance(value, torch.Tensor) and value.device.type != 'cpu':
        raise ValueError('CPU tensor required')
    return torch.as_tensor(value, dtype=torch.float32, device='cpu')


def _vector(value, size):
    vector = _cpu(value)
    if vector.shape != (size,) or not torch.isfinite(vector).all():
        raise ValueError(f'expected a finite vector with {size} elements')
    return vector


def _events(value):
    if value is None:
        return None
    events = _cpu(value)
    if events.ndim != 2 or events.shape[1] != EVENT_DIM or not torch.isfinite(events).all():
        raise ValueError('expected finite events of shape [n, 13]')
    return events if events.shape[0] else None


def _base(ego_pos, goal):
    # NumPy direction and normalization order from sim_shared/environment.py.
    for value in (ego_pos, goal):
        _vector(value, 3)
    direction = np.asarray(goal) - np.asarray(ego_pos)
    direction = direction / (np.linalg.norm(direction) + 1e-6)
    return _cpu(direction) * 3.0


def _weights(distances, reliability):
    # project/src/era_framework/agents/bank.py: KnowledgeBank.retrieve
    return torch.softmax(-distances / 0.1 + torch.log(reliability + 1e-8), dim=0)


def _select(arm, rows, query_energy):
    actions = _cpu([row['action'] for row in rows])
    ids = [row['id'] for row in rows]
    diagnostic = {'retrieved_ids': ids, 'weights': [], 'would_pass_mask': [],
                  'screen_mask': [], 'successors': [], 'energy_deltas': [],
                  'neighborhoods': [], 'selected_row_ids': []}
    if arm == 'plain_latent_1nn':
        return actions[0], dict(diagnostic, selection='nearest', selected_row_ids=ids[:1])

    weights = _weights(_cpu([row['distance_sq'] for row in rows]),
                       _cpu([row['reliability'] for row in rows]))
    would_pass = [row['next_energy'] < query_energy for row in rows]
    screen = would_pass if arm == 'era_ep100' else [True] * len(rows)
    diagnostic.update(weights=weights.tolist(), would_pass_mask=would_pass, screen_mask=screen,
                      successors=[row['successor'] for row in rows],
                      energy_deltas=[row['energy_delta'] for row in rows])
    survivors = [row_id for row_id, keep in zip(ids, screen) if keep]
    if not survivors:
        return actions[0], dict(diagnostic, selection='nearest_fallback', selected_row_ids=ids[:1])
    passed = torch.tensor(screen, dtype=torch.bool, device='cpu')
    shortlisted_actions, shortlisted_weights = actions[passed], weights[passed]
    if len(survivors) == 1:
        return shortlisted_actions[0], dict(diagnostic, selection='single_survivor', selected_row_ids=survivors)
    # Use the archived selector. Expose its intermediate values for replay/audit.
    action, adjacency, masses, winner = clustered_bayesian_selection(shortlisted_actions, shortlisted_weights)
    neighborhoods = [[row_id for row_id, keep in zip(survivors, mask) if keep]
                     for mask in adjacency.tolist()]
    return action, dict(diagnostic, selection='cluster', selected_row_ids=neighborhoods[winner],
                        selected_neighborhood_center_id=survivors[winner],
                        neighborhoods=[{'center_id': center, 'row_ids': members, 'weight': weight}
                                       for center, members, weight in zip(survivors, neighborhoods, masses.tolist())])


def _decision(arm, events, base, artifact_ids, **extra):
    return {'schema': TRACE_SCHEMA, 'arm': arm, 'events': [] if events is None else events.tolist(),
            'base_velocity': base.tolist(), 'command_units': 'm/s', 'command_frame': 'world',
            'artifact_sha256': dict(artifact_ids), **extra}


def _command(base, action, diagnostic):
    return {**diagnostic, 'policy_output': action.tolist(), 'command': (base + action).tolist()}


class EraCPU:
    def __init__(self, arm, encoder, psi, gamma, stabilizer, latents, actions, reliability, artifact_ids):
        if arm not in ('era_ep100', 'plain_latent_1nn', 'era_ep100_filter_off'):
            raise ValueError(f'invalid ERA arm: {arm!r}')
        self.arm = arm
        self._encoder = encoder
        self._psi, self._gamma, self._stabilizer = psi, gamma, stabilizer
        self._latents, self._actions, self._reliability = latents, actions, reliability
        self._artifact_ids = dict(artifact_ids)

    def _rank(self, z):
        # Use exactly the archived k=5 call. topk(k=6) can reorder equal distances.
        query_norm = (z ** 2).sum(dim=1, keepdim=True)
        bank_norm = (self._latents ** 2).sum(dim=1)
        distances = (query_norm + bank_norm - 2 * (z @ self._latents.t())).squeeze(0)
        count = min(K, len(distances))
        values, ids = torch.topk(distances, count, largest=False)
        if len(distances) > K:
            remaining = distances.clone()
            remaining[ids] = torch.inf
            spare = torch.argmin(remaining).reshape(1)
            ids = torch.cat((ids, spare))
            values = torch.cat((values, distances[spare]))
        return values, ids

    def _predict(self, z, actions, current_energy):
        p = self._stabilizer.P
        next_latents = z @ self._psi + actions @ self._gamma.t()
        next_energy = ((next_latents @ p) * next_latents).sum(dim=1)
        passed = self._stabilizer.is_stable_batch(z, next_latents)
        return (next_latents.tolist(), next_energy.tolist(),
                (next_energy - current_energy).tolist(), passed.tolist())

    def _trace_rows(self, z, current_energy):
        distances, ids = self._rank(z)
        actions = self._actions[ids]
        rows = [{'id': row_id, 'distance_sq': distance, 'action': action,
                 'latent': latent, 'reliability': reliability}
                for row_id, distance, action, latent, reliability in
                zip(ids.tolist(), distances.tolist(), actions.tolist(), self._latents[ids].tolist(),
                    self._reliability[ids].tolist())]
        if self.arm != 'plain_latent_1nn':
            successors, energies, deltas, passes = self._predict(z, actions[:K], current_energy)
            if len(rows) > K:
                # Only the first five participate in the original decision. Evaluate
                # the spare at the refill batch size and save its row-level screen.
                extra_z, extra_energy, extra_delta, extra_pass = self._predict(z, actions[1:], current_energy)
                successors.append(extra_z[-1])
                energies.append(extra_energy[-1])
                deltas.append(extra_delta[-1])
                passes.append(extra_pass[-1])
            for row, successor, energy, delta, would_pass in zip(rows, successors, energies, deltas, passes):
                row.update(successor=successor, next_energy=energy, energy_delta=delta, would_pass=would_pass)
        return rows

    @torch.inference_mode()
    def decide(self, events, ego_pos, goal):
        events = _events(events)
        base = _base(ego_pos, goal)
        trace = _decision(self.arm, events, base, self._artifact_ids, query_latent=None, query_energy=None, ranked_rows=[])
        if events is None:
            trace['selection'] = 'empty_observations'
        elif len(self._latents) == 0:
            trace['selection'] = 'empty_bank'
            trace['query_latent'] = self._encoder(events).reshape(-1).tolist()
        else:
            query = self._encoder(events).reshape(1, -1)
            trace['query_latent'] = query.reshape(-1).tolist()
            if self.arm != 'plain_latent_1nn':
                trace['query_energy'] = self._stabilizer.get_energy(query).item()
            trace['ranked_rows'] = self._trace_rows(query, trace['query_energy'])
        return {**trace, **replay(trace)}


class BCCPU:
    arm = 'bc_il'

    def __init__(self, policy, artifact_ids):
        self._policy = policy
        self._artifact_ids = dict(artifact_ids)

    @torch.inference_mode()
    def decide(self, events, ego_pos, goal):
        events = _events(events)
        base = _base(ego_pos, goal)
        action = torch.zeros_like(base) if events is None else self._policy.predict(events)
        trace = _decision(self.arm, events, base, self._artifact_ids,
                          selection='empty_observations' if events is None else 'bc_policy')
        return {**trace, **_command(base, _vector(action, 3), {})}


@torch.inference_mode()
def replay(trace, *, remove_row_id=None):
    """Recompute from saved inputs. A row deletion keeps order and takes the spare."""
    if trace['schema'] != TRACE_SCHEMA or trace['arm'] not in ARMS:
        raise ValueError('unsupported decision trace')
    base = _vector(trace['base_velocity'], 3)
    if trace['arm'] == 'bc_il':
        if remove_row_id is not None:
            raise ValueError('BC-IL has no retrieved memory rows')
        return _command(base, _vector(trace['policy_output'], 3), {'selection': trace['selection']})
    rows = trace['ranked_rows']
    if len(rows) > K + 1 or len({row['id'] for row in rows}) != len(rows):
        raise ValueError('invalid ranked rows in trace')
    if remove_row_id is not None:
        eligible = rows[:1] if trace['arm'] == 'plain_latent_1nn' else rows[:K]
        if not any(row['id'] == remove_row_id for row in eligible):
            raise ValueError('row to remove was not retrieved')
        rows = [row for row in rows if row['id'] != remove_row_id]
    if not rows:
        return _command(base, torch.zeros_like(base), {'retrieved_ids': [],
                        'selection': 'memory_removed_empty' if remove_row_id is not None else trace['selection']})
    shortlist = rows[:1] if trace['arm'] == 'plain_latent_1nn' else rows[:K]
    action, diagnostic = _select(trace['arm'], shortlist, trace['query_energy'])
    return _command(base, action, diagnostic)


def _tensor(value, shape):
    if (not isinstance(value, torch.Tensor) or value.shape != shape or value.device.type != 'cpu' or
            value.dtype != torch.float32 or not torch.isfinite(value).all()):
        raise ValueError(f'expected finite archived CPU float32 tensor of shape {shape}')
    return value


@torch.random.fork_rng(devices=[])
def build_frozen(arm, payloads):
    # fork_rng(devices=[]) isolates CPU model construction from caller RNG state.
    def snapshot(key):
        return torch.load(io.BytesIO(payloads[key]), map_location='cpu', weights_only=True)

    pins = {key: ASSETS[key][1] for key in payloads}
    if arm == 'bc_il':
        payload = snapshot('bc_il')
        config = ModelConfig(**payload['model_config'])
        if config.input_dim != EVENT_DIM or config.action_dim != 3:
            raise ValueError('incompatible BC-IL input or output dimensions')
        with torch.device('cpu'):
            model = BehavioralCloningPolicy(config, device='cpu').float()
        model.load_state_dict(payload['state_dict'], strict=True)
        return BCCPU(model.eval().requires_grad_(False), pins)
    if arm not in ARMS:
        raise ValueError(f'unsupported controller arm: {arm!r}')
    checkpoint, bank = snapshot('full_era_ep100'), snapshot('full_era_bank')
    latent_dim, count = 128, 30650
    with torch.device('cpu'):
        encoder = ERAEncoder(EVENT_DIM, latent_dim).float()
        stabilizer = LyapunovStabilizer(latent_dim).float()
    encoder.load_state_dict(checkpoint['encoder'], strict=True)
    psi = _tensor(checkpoint['Psi'], (latent_dim, latent_dim))
    gamma = checkpoint['Gamma']
    if gamma.shape == (3, latent_dim):
        gamma = gamma.t()
    gamma = _tensor(gamma, (latent_dim, 3))
    latents = _tensor(bank['latents'], (count, latent_dim))
    actions = _tensor(bank['actions'], (count, 3))
    reliability = _tensor(bank['reliability'].reshape(-1), (count,))
    if torch.any(reliability < 0):
        raise ValueError('negative archived reliability')
    return EraCPU(arm, encoder.eval().requires_grad_(False), psi, gamma, stabilizer.eval(),
                  latents, actions, reliability, pins)
