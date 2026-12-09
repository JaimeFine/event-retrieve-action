"""Scored worker entry. The supervisor supplies its pinned manifest identity."""
import json
import os
from pathlib import Path

from plan import digest, file_sha, schedule_for
from isaac_worker import main


def resolve(scenario):
    path = Path(os.environ['ERA_SCORED_MANIFEST'])
    if file_sha(path) != os.environ['ERA_SCORED_MANIFEST_SHA256']:
        raise ValueError('scored worker manifest hash mismatch')
    manifest = json.loads(path.read_bytes())
    schedule, ids = schedule_for(manifest['seed_partitions'])
    if (schedule != manifest['schedule'] or digest(schedule) != manifest['schedule_sha256']
            or scenario not in ids):
        raise ValueError(f'scenario {scenario} outside verified scored schedule')
    return next(row['difficulty'] for row in schedule if row['scenario'] == scenario)


if __name__ == '__main__':
    main(resolve)
