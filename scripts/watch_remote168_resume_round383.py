"""Continuously watch node168 recovery and the shared new-node experiment outputs."""
import datetime
import fcntl
import json
from pathlib import Path
import time
import urllib.request

ROOT = Path('/cpfs01/pnx/power_agent')
OUT = ROOT/'artifacts/session_continuation_round383_20261026/remote168_watch'
ENDPOINT = 'http://109.22.128.168:18600'
SKILLS = ROOT/'artifacts/progress_confirmation_round375_20261025'
TB = ROOT/'artifacts/progress_exploration_round355_20261025'


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def successful_request(since):
    for journal in (SKILLS/'jobs').glob('*/physical_calls.jsonl'):
        with journal.open('rb') as stream:
            stream.seek(max(0, journal.stat().st_size-262144))
            lines = stream.read().decode(errors='replace').splitlines()
        for line in reversed(lines):
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if (row.get('backend') == ENDPOINT and row.get('status') == 200
                    and row.get('at', '') >= since):
                return dict(journal=str(journal), at=row['at'])
    return None


def newnode_progress():
    jobs = []
    root = ROOT/'artifacts/qwen35_newnode_full_round383_20261026/jobs'
    for folder in root.glob('*'):
        item = dict(job=folder.name, progress=read(folder/'progress.json'),
                    terminal=read(folder/'terminal.json'))
        journal = folder/'physical_calls.jsonl'
        if journal.exists():
            with journal.open('rb') as stream:
                stream.seek(max(0, journal.stat().st_size-32768))
                lines = stream.read().decode(errors='replace').splitlines()
            for line in reversed(lines):
                try:
                    request = json.loads(line)
                except ValueError:
                    continue
                item['latest_request'] = {k:request.get(k) for k in ('at', 'status', 'error')}
                stamp = request.get('at')
                if stamp:
                    age = (datetime.datetime.now(datetime.timezone.utc)-datetime.datetime.fromisoformat(stamp)).total_seconds()
                    item['request_age_seconds'] = round(age)
                    item['recent_successful_inference'] = age < 300 and request.get('status') == 200
                break
        evaluations = [read(p) for p in (folder/'runs').glob('*/s_*/evals/*.json')]
        item.update(evaluated_rounds=len(evaluations), passed_rounds=sum(bool(e.get('passed')) for e in evaluations))
        jobs.append(item)
    return jobs


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    ready_since = None
    with (OUT/'watch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            row = dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                       endpoint=ENDPOINT, phase='waiting_for_server', newnode_jobs=newnode_progress())
            try:
                with opener.open(ENDPOINT+'/health', timeout=4) as response:
                    assert response.status == 200
                with opener.open(ENDPOINT+'/model_info', timeout=4) as response:
                    model = json.load(response)
                if Path(model.get('model_path', '')).name != 'Qwen3.5-35B-A3B':
                    raise RuntimeError('Unexpected model: '+str(model.get('model_path')))
                ready_since = ready_since or row['at']
                row.update(phase='ready_waiting_for_queue_inference', ready_since=ready_since,
                           model_path=model['model_path'],
                           terminalbench_admitted=ENDPOINT in read(TB/'endpoints.json').get('ready', []),
                           skills_admitted=ENDPOINT in read(SKILLS/'status.json').get('ready_endpoints', []))
                inference = successful_request(ready_since)
                if inference:
                    row.update(phase='inference_confirmed', inference=inference)
            except Exception as exc:
                ready_since = None
                row['error'] = str(exc)
            temp = OUT/'status.tmp'
            temp.write_text(json.dumps(row, indent=2)+'\n')
            temp.replace(OUT/'status.json')
            with (OUT/'samples.jsonl').open('a') as log:
                log.write(json.dumps(row)+'\n')
            time.sleep(10)


if __name__ == '__main__':
    main()
