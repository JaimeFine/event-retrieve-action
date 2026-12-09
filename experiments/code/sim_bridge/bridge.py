"""CPU-testable ERA bridge. Simulator runtime is supplied by the caller."""
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import random
import re

import numpy as np


ATOL = 1e-5
SMOKE = {7241000: 'medium', 9241000: 'extreme'}
KEY_SCHEMA = 'era-sha256-pcg64-slot-draw-v1'


def canonical(value):
    return json.dumps(value, ensure_ascii=True, allow_nan=False, sort_keys=True,
                      separators=(',', ':')).encode('ascii')


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def smoke_difficulty(scenario):
    if type(scenario) is not int or scenario not in SMOKE:
        raise ValueError('only smoke scenarios 7241000 and 9241000 are allowed')
    return SMOKE[scenario]


def freeze_goal(scenario, ego_start):
    direction = np.random.RandomState(scenario).normal(size=3)
    direction[2] = abs(direction[2]) + 0.1
    direction /= np.linalg.norm(direction) + 1e-8
    return np.asarray(ego_start) + direction * 100.0


class _EventDraws:
    def __init__(self, namespace, key, ledger):
        self.namespace = namespace
        self.key = key
        self.ledger = ledger
        self.index = 0

    def _draw(self, operation, args, **kwargs):
        key = [*self.key, self.index]
        self.index += 1
        seed = int(digest([*self.namespace, *key]), 16)
        rng = np.random.Generator(np.random.PCG64(seed))
        value = getattr(rng, operation)(*args, **kwargs).item() if operation == 'choice' else rng.uniform(*args)
        parameters = (dict(items=list(args[0]), probabilities=cpu_array(kwargs['p']).tolist())
                      if operation == 'choice' else dict(low=float(args[0]), high=float(args[1])))
        self.ledger.append({'key': key, 'operation': operation, 'parameters': parameters, 'value': value})
        return value

    def choice(self, items, *, p):
        return self._draw('choice', (items,), p=p)

    def uniform(self, lo, hi):
        return self._draw('uniform', (lo, hi))


class KeyedSpawner:
    """Keep the real spawner and key its RNG to the event's first free pool slot."""
    def __init__(self, env, spawner_factory, difficulty, scenario):
        self.env = env
        self.factory = spawner_factory
        self.namespace = (KEY_SCHEMA, difficulty, scenario)
        self.start(0)

    def start(self, step):
        self.step = step
        self.ledger = []
        self.used = set()

    def spawn_event(self, ego_pos, ego_vel, profile):
        slot = next((item.name for item in self.env.intruders
                     if item not in self.env.active_scenario_intruders), None)
        if slot is None or slot in self.used:
            raise ValueError('spawn did not advance to a free, unique pool slot')
        self.used.add(slot)
        draws = _EventDraws(self.namespace, [self.step, slot], self.ledger)
        cases = self.factory(draws).spawn_event(ego_pos, ego_vel, profile)
        if not cases:
            raise ValueError('archived spawner returned an empty event')
        return cases


def pair_evidence(reset, first_action, exogenous):
    return {key: digest(value) for key, value in (
        ('reset', reset), ('first_action', first_action), ('exogenous', exogenous))}


def pair_gate(reference, actual, callback):
    keys = {'reset', 'first_action', 'exogenous'}
    if set(reference) != keys or set(actual) != keys:
        raise ValueError('pairing mismatch: incomplete evidence')
    bad = sorted(key for key in keys if reference[key] != actual[key])
    if bad:
        raise ValueError(f'pairing mismatch: {", ".join(bad)}')
    return callback()


def compare_draws(ledgers):
    seen = {}
    common = set()
    for ledger in ledgers:
        local = set()
        for row in ledger:
            key = tuple(row['key'])
            if key in local:
                raise ValueError(f'duplicate draw key {key}')
            local.add(key)
            if key in seen:
                if seen[key] != row:
                    raise ValueError(f'shared draw mismatch {key}')
                common.add(key)
            else:
                seen[key] = row
    return len(common)


def cpu_array(value):
    if hasattr(value, 'detach'):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def vector(value, size=3):
    a = cpu_array(value)
    if a.shape != (size,) or not np.isfinite(a).all():
        raise ValueError(f'expected a finite vector of length {size}')
    return a


def equivalent(left, right, what):
    if not np.allclose(vector(left), vector(right), rtol=0, atol=ATOL):
        raise ValueError(f'{what} mismatch: {left!r} vs {right!r}')


def execute(env, trace, replay, *, record=None):
    command = vector(trace['command']).astype(np.float32)
    equivalent(command, vector(trace['base_velocity']) + vector(trace['policy_output']), 'base plus policy')
    recomputed = replay(trace)['command']
    equivalent(command, recomputed, 'trace replay')
    payload = command.reshape(1, 3).copy()
    env.ego_view.set_linear_velocities(payload)
    readback = vector(env.ego.get_linear_velocity()).tolist()
    data = dict(requested=command.tolist(), setter_argument=payload[0].tolist(),
                immediate_readback=readback, replayed=recomputed)
    if record is not None:
        record(data)
    equivalent(recomputed, data['setter_argument'], 'setter argument')
    equivalent(recomputed, readback, 'immediate readback')
    env.world.step(render=False)
    data['post_physics_velocity'] = vector(env.ego.get_linear_velocity()).tolist()
    return data


def detector(env, drone_type, bird_type):
    """Use the archived detector and verify its row/ID alignment explicitly."""
    events, radii = env.detection()
    ego_pos = vector(env.ego.get_world_pose()[0])
    ego_vel = vector(env.ego.get_linear_velocity())
    ids, expected, expected_radii = [], [], []
    for item in env.active_scenario_intruders:
        pos, vel = item.get_state()
        relative = vector(pos) - ego_pos
        if np.linalg.norm(relative) <= env.d_threshold:
            type_code = 0 if isinstance(item, drone_type) else (1 if isinstance(item, bird_type) else 2)
            ids.append(item.name)
            expected.append(np.concatenate(([type_code], relative, vector(vel) - ego_vel,
                                            ego_vel, env.ego_goal - ego_pos)))
            expected_radii.append(item.radius)
    if not ids and events is None and radii is None:
        return None, None, []
    rows = cpu_array(events).astype(np.float32)
    sizes = cpu_array(radii).astype(np.float32)
    if (rows.shape != (len(ids), 13) or sizes.shape != (len(ids),)
            or not ids or len(set(ids)) != len(ids)
            or not np.array_equal(rows, np.asarray(expected, dtype=np.float32))
            or not np.array_equal(sizes, np.asarray(expected_radii, dtype=np.float32))):
        raise ValueError('archived detection row/ID alignment mismatch')
    return events, radii, ids


@dataclass
class Counters:
    decisions: int = 0
    warnings: int = 0
    collisions: int = 0
    frames: int = 0
    goal_reached: bool = False

    def observe(self, has_events, distance, surface, safety_threshold):
        if self.goal_reached:
            raise ValueError('cannot append frames after goal termination')
        self.frames += 1
        self.decisions += int(has_events)
        self.goal_reached = bool(distance < 2.0)
        collision = int(surface is not None and surface < 0.0)
        warning = int(surface is not None and 0.0 <= surface < safety_threshold)
        if not self.goal_reached:
            self.collisions += collision
            self.warnings += warning
        return dict(goal_reached=self.goal_reached, goal_distance=float(distance),
                    collision=collision, warning=warning, min_surface_distance=surface)

    def dense_safe_progress(self):
        return (self.decisions - self.warnings - self.collisions) / max(1, self.decisions)


_NAME = re.compile(r'[a-zA-Z0-9][a-zA-Z0-9._-]{0,79}\Z', re.ASCII)
_WINDOWS_DEVICE = re.compile(r'(?:CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9])(?:\.|$)', re.I)


def component(name):
    if not isinstance(name, str) or not _NAME.fullmatch(name) or name.endswith('.') or _WINDOWS_DEVICE.match(name):
        raise ValueError(f'unsafe path component: {name!r}')
    return name


@dataclass(frozen=True)
class Attempt:
    path: Path

    @classmethod
    def create(cls, root, name):
        name = component(name)
        root = Path(root)
        if not root.is_absolute() or root.resolve(strict=True) != root or not root.is_dir():
            raise ValueError('run root must be an existing absolute directory without aliases')
        target = root / name
        target.mkdir(mode=0o700, exist_ok=False)
        return cls(target)

    def open(self, name):
        target = self.path / component(name)
        if target.resolve() != target or not self.path.is_dir():
            raise ValueError('aliased attempt or output path')
        return target.open('xb')

    def write(self, name, value):
        data = canonical(value) + b'\n'
        with self.open(name) as output:
            output.write(data)
        return self.path / name


def _change(original, result):
    return float(np.linalg.norm(vector(result) - vector(original)))


def memory_diagnostics(trace, replay, *, seed):
    if trace['arm'] != 'era_ep100':
        raise ValueError('requires the full ERA trace')
    baseline = replay(trace)['command']
    off = replay({**trace, 'arm': 'era_ep100_filter_off'})['command']
    ids = trace['retrieved_ids']

    def remove(row_id):
        result = replay(trace, remove_row_id=row_id)
        refill = [row for row in result['retrieved_ids'] if row not in ids]
        return dict(removed_id=row_id, refill_id=refill[0] if refill else None,
                    command=result['command'], command_delta_mps=_change(baseline, result['command']))

    return dict(filter_off=dict(command=off, command_delta_mps=_change(baseline, off)),
                nearest=remove(ids[0]) if ids else None,
                control=remove(random.Random(seed).choice(ids[1:])) if len(ids) > 1 else None)


def object_sensitivity(frame, controller, first_id, comparison_id):
    trace, ids = frame['trace'], frame['object_ids']
    events = trace['events']
    if len(set(ids)) != len(events) or len(ids) != len(events) or first_id == comparison_id:
        raise ValueError('object removal requires two distinct, aligned object IDs')
    if any(name not in ids for name in (first_id, comparison_id)) or controller.arm != trace['arm']:
        raise ValueError('object ID or controller mismatch')
    removals = []
    for name in (first_id, comparison_id):
        reduced = [row for object_id, row in zip(ids, events) if object_id != name]
        result = controller.decide(reduced, frame['ego_position'], frame['goal'])
        if result['artifact_sha256'] != trace['artifact_sha256']:
            raise ValueError('object diagnostic artifact mismatch')
        removals.append(dict(removed_id=name, command=result['command'],
                             command_delta_mps=_change(trace['command'], result['command'])))
    return dict(endpoint='command_sensitivity', removals=removals)


def frozen_digest(controller):
    """Digest the loaded CPU weights and memory (distinct from archive file hashes)."""
    if controller.arm == 'bc_il':
        modules = {'policy': controller._policy}
        tensors = {}
    elif controller.arm in ('era_ep100', 'era_ep100_filter_off', 'plain_latent_1nn'):
        modules = {'encoder': controller._encoder, 'stabilizer': controller._stabilizer}
        tensors = {name: getattr(controller, f'_{name}')
                   for name in ('psi', 'gamma', 'latents', 'actions', 'reliability')}
    else:
        raise ValueError('unrecognized frozen controller')
    for module_name, module in modules.items():
        tensors.update((f'{module_name}.{k}', v) for k, v in module.state_dict().items())
    h = hashlib.sha256()
    h.update(canonical([controller.arm, sorted(modules)]))
    for name, tensor in sorted(tensors.items()):
        array = cpu_array(tensor)
        h.update(canonical([name, array.dtype.str, array.shape]))
        h.update(np.ascontiguousarray(array).tobytes())
    return h.hexdigest()
