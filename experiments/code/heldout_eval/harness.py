"""CPU harness control plane. No imports of simulator or training entry points."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import zipfile

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[1] / 'evidence_archive' / '2026-11-24-local-v1' / 'era-baseline.zip'
ARCHIVE_SHA = '92ecdfc4c6155ddf6defa5ef801ef273b800347fa5a24d754167389813641b10'
RUNS = HERE / 'runs'
ARMS = ('era_ep100', 'bc_il', 'plain_latent_1nn', 'era_ep100_filter_off')
ASSETS = {
    'full_era_ep100': ('datasets/checkpoints/full/agent_finetuned_99.pt',
                       '5fd1adff5b66f9937f73a4c1de1174f501c7f8ce917a7e084ee62496d30dcc06'),
    'full_era_bank': ('datasets/checkpoints/full/knowledge_bank_snapshot_99.pt',
                      'bf06b6b457cd60045bb038dbd6566bfcca2950992556a0d3b7b2a3fdc750918d'),
    'bc_il': ('src/artifacts/bc_policy.pt',
              'd53260c61a09e7f12f691e632c1dcd02524c201af1b15ed0833f944093e2bf1c'),
}


class FrozenArchive:
    """Check the ZIP and asset pins before loading. No extraction or caching."""

    def __enter__(self):
        self._file = ARCHIVE.open('rb')
        try:
            digest = hashlib.sha256()
            for block in iter(lambda: self._file.read(1 << 20), b''):
                digest.update(block)
            if digest.hexdigest() != ARCHIVE_SHA:
                raise ValueError('archive SHA-256 mismatch')
            self._file.seek(0)
            self._zip = zipfile.ZipFile(self._file, 'r')
            return self
        except BaseException:
            self._file.close()
            raise

    def __exit__(self, *_):
        try:
            self._zip.close()
        finally:
            self._file.close()

    def member(self, path):
        matches = [item for item in self._zip.infolist() if item.filename == path]
        if not matches:
            raise FileNotFoundError(path)
        if len(matches) != 1:
            raise ValueError(f'duplicate archive member: {path}')
        return self._zip.read(matches[0])

    def asset(self, name):
        member, expected = ASSETS[name]
        payload = self.member('project/' + member)
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError(f'SHA-256 mismatch: {member}')
        return payload


def _load_models(arm, payloads):
    try:
        from controllers import build_frozen
    except ModuleNotFoundError as exc:
        if exc.name == 'torch':
            raise RuntimeError('CPU PyTorch is required for the archived controllers; no fallback') from exc
        raise
    return build_frozen(arm, payloads)


def load_arm(arm):
    """Explicit identity; selecting a controller cannot call a training factory."""
    if arm not in ARMS:
        raise ValueError(f'unsupported controller arm: {arm!r}')
    keys = ('bc_il',) if arm == 'bc_il' else ('full_era_ep100', 'full_era_bank')
    with FrozenArchive() as archive:
        payloads = {key: archive.asset(key) for key in keys}
    return _load_models(arm, payloads)


# Flat paths eliminate traversal, ADS and intermediate link components.
_NAME = re.compile(r'[a-zA-Z0-9][a-zA-Z0-9._-]{0,79}\Z', re.ASCII)
_DEVICES = re.compile(r'(?:CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9])(?:\.|$)', re.I)


def _name(text):
    if (not isinstance(text, str) or not _NAME.fullmatch(text) or
            text.endswith('.') or _DEVICES.match(text)):
        raise ValueError(f'not a flat, portable output name: {text!r}')
    return text


@dataclass(frozen=True)
class RunOutputs:
    """Exclusive writer in a private, local run root; retry with a new run ID."""
    run_id: str
    names: frozenset

    @classmethod
    def create(cls, run_id, outputs):
        run_id = _name(run_id)
        names = tuple(_name(output) for output in outputs)
        if len({name.lower() for name in names}) != len(names):
            raise ValueError('duplicate output names')
        run = RUNS / run_id
        if RUNS.resolve() != RUNS or run.resolve() != run:
            raise ValueError('run root or ID aliases another path')
        RUNS.mkdir(exist_ok=True)
        run.mkdir(exist_ok=False)
        return cls(run_id, frozenset(names))

    def write_json(self, name, document):
        name = _name(name)
        if name not in self.names:
            raise ValueError(f'output was not declared: {name!r}')
        payload = _canonical(document)
        root = RUNS / _name(self.run_id)
        target = root / name
        if target.resolve() != target or not root.is_dir():
            raise ValueError('run directory or output aliases another path')
        with target.open('xb') as file:
            file.write(payload + b'\n')
        return target


def _validate_json(value):
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise ValueError('canonical JSON object keys must be strings')
        for item in value.values():
            _validate_json(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _validate_json(item)


def _canonical(value):
    _validate_json(value)
    return json.dumps(value, sort_keys=True, allow_nan=False,
                      separators=(',', ':'), ensure_ascii=True).encode('ascii')


@dataclass(frozen=True)
class PreActionEvidence:
    difficulty: str
    scenario_id: str
    world_sha256: str
    exogenous_sha256: str


def pre_action_evidence(difficulty, scenario_id, world_state, exogenous_inputs, *, schema, dtype, prng):
    """Hash supplied evidence, not a seed. Simulator must verify snapshot completeness."""
    if (difficulty not in ('medium', 'extreme') or
            not all(isinstance(tag, str) and tag for tag in (scenario_id, schema, dtype, prng))):
        raise ValueError('invalid scenario identity or metadata')
    if not isinstance(world_state, dict) or not world_state:
        raise ValueError('missing pre-action world state')
    if not isinstance(exogenous_inputs, dict) or not exogenous_inputs:
        raise ValueError('missing keyed exogenous inputs')
    metadata = {'difficulty': difficulty, 'scenario_id': scenario_id,
                'schema': schema, 'dtype': dtype, 'prng': prng}

    def digest(kind, payload):
        return hashlib.sha256(_canonical({'kind': kind, 'metadata': metadata,
                                          'payload': payload})).hexdigest()

    return PreActionEvidence(difficulty, scenario_id, digest('world', world_state),
                             digest('exogenous', exogenous_inputs))


def score_paired(evidence_by_arm, scorer):
    """Digest barrier only, not authorization to score or a metric implementation."""
    if set(evidence_by_arm) != set(ARMS):
        raise ValueError('pre-action evidence required for each of the four core arms')
    entries = [evidence_by_arm[arm] for arm in ARMS]
    if any(not isinstance(e, PreActionEvidence) or e.difficulty not in ('medium', 'extreme')
           or not e.scenario_id or any(not re.fullmatch(r'[0-9a-f]{64}', h)
                                      for h in (e.world_sha256, e.exogenous_sha256))
           for e in entries):
        raise ValueError('invalid pre-action evidence')
    if any(e != entries[0] for e in entries[1:]):
        raise ValueError('pre-action scenario identity or digest mismatch; scoring aborted')
    return scorer()
