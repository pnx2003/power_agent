"""Keep a ten-host inference load history, with unavailable data left unknown."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.queue_skills_tuning_round416 import write
from scripts.queue_eight_node_round428 import HOSTS

ENDPOINTS = dict(HOSTS, **{'164': 'http://109.22.128.164:8000', '141': 'http://109.22.128.141:8000',
    'glm145': 'http://109.22.128.145:8000'})
RUN = ROOT / 'artifacts/ten_node_utilization_round447_20261031'
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def sample(item):
    role, endpoint = item
    try:
        headers={}
        if role=='glm145':
            key=json.loads(Path('/cpfs01/pnx/.codex_lhy/glm145_probe_private.json').read_text())['key']
            headers={'Authorization':'Bearer '+key}
        with OPENER.open(urllib.request.Request(endpoint + '/get_load',headers=headers), timeout=4) as response:
            data = json.load(response)
        if data is None:
            return role, dict(running=None, waiting=None)
        return role, dict(running=sum(r.get('num_reqs', 0) or 0 for r in data),
                          waiting=sum(r.get('num_waiting_reqs', 0) or 0 for r in data))
    except (OSError, ValueError):
        return role, dict(running=None, waiting=None)


if __name__ == '__main__':
    with ThreadPoolExecutor(max_workers=11) as pool:
        while True:
            counts = dict(pool.map(sample, ENDPOINTS.items()))
            row = dict(at=time.time(), hosts=counts,
                known_running_total=sum(v['running'] for v in counts.values() if v['running'] is not None),
                unknown_hosts=[k for k, v in counts.items() if v['running'] is None])
            with (RUN / 'load_samples.jsonl').open('a') as stream:
                stream.write(json.dumps(row) + '\n')
            write(RUN / 'load_latest.json', row)
            time.sleep(15)
