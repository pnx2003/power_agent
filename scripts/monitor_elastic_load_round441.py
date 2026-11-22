"""Record backend-reported inference load separately from request reservations."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import itertools
import json
import os
from pathlib import Path
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.queue_skills_tuning_round416 import write
from scripts.queue_eight_node_round428 import HOSTS

RUN = ROOT / 'artifacts/elastic_utilization_round441_20261031'
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def load(item):
    role, endpoint = item
    try:
        with OPENER.open(endpoint + '/get_load', timeout=4) as response:
            rows = json.load(response)
        if rows is None:
            return role, None
        return role, sum((r.get('num_reqs', 0) or 0) + (r.get('num_waiting_reqs', 0) or 0) for r in rows)
    except (OSError, ValueError):
        return role, None


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--watch', action='store_true')
    parser.add_argument('--interval', type=float, default=10)
    args = parser.parse_args()
    for key in list(os.environ):
        if key.lower() in ['http_proxy', 'https_proxy', 'all_proxy']:
            os.environ.pop(key)
    RUN.mkdir(exist_ok=True)
    for index in (itertools.count() if args.watch else range(9)):
        with ThreadPoolExecutor(max_workers=8) as pool:
            counts = dict(pool.map(load, HOSTS.items()))
        registry = Path('/tmp/power_agent_actor_reservations_round348.json')
        reservations = json.loads(registry.read_text())['reservations']
        reserved = {role: sum(r['slots'] for r in reservations
                    if r['endpoint'] == endpoint.removeprefix('http://')) for role, endpoint in HOSTS.items()}
        row = dict(at=time.time(), requests=counts, observed_total=sum(n for n in counts.values() if n is not None),
            unknown_hosts=[h for h, n in counts.items() if n is None],
            reservations=reserved, reserved_total=sum(reserved.values()))
        with (RUN / 'load_samples.jsonl').open('a') as stream:
            stream.write(json.dumps(row) + '\n')
        write(RUN / 'load_latest.json', row)
        print(json.dumps(row), flush=True)
        if args.watch or index < 8:
            time.sleep(args.interval)
