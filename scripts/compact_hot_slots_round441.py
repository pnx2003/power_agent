"""Keep shared admission's working table small without losing release history."""
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.shared_endpoint_actor_reservations import REGISTRY, locked_registry, HOT_RELEASE_KINDS
from scripts.queue_skills_tuning_round416 import write

RUN = ROOT / 'artifacts/elastic_utilization_round441_20261031'


def compact():
    with locked_registry() as data:
        hot = [row for row in data['released'] if row['kind'] in HOT_RELEASE_KINDS]
        if len(hot) <= 64:
            return 0
        archived = hot[:-32]
        archive = REGISTRY.with_name(REGISTRY.stem + '.released.jsonl')
        with archive.open('a') as stream:
            for row in archived:
                stream.write(json.dumps(row) + '\n')
        tokens = {row['token'] for row in archived}
        data['released'] = [row for row in data['released'] if row['token'] not in tokens]
        data['released_archive'] = str(archive)
        data['archived_release_count'] = data.get('archived_release_count', 0) + len(archived)
        return len(archived)


if __name__ == '__main__':
    total = 0
    while True:
        total += compact()
        write(RUN / 'compaction_status.json', dict(at=time.time(), archived_by_compactor=total,
              working_bytes=REGISTRY.stat().st_size, active_reservations_unchanged=True))
        time.sleep(1)
