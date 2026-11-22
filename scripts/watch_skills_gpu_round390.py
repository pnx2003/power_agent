"""Record real GPU load and request activity for the resumed SkillsBench queue."""
import datetime as dt
import json
from pathlib import Path
import subprocess
import time
import urllib.request

ROOT = Path('/cpfs01/pnx/power_agent/artifacts/skills_resume_round389_20261027/local')


def main():
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    peak = 0
    while True:
        record = dict(at=dt.datetime.now(dt.timezone.utc).isoformat())
        try:
            with opener.open('http://127.0.0.1:18600/get_load', timeout=3) as r:
                loads = json.load(r)
            record['running_requests'] = sum(r.get('num_reqs', 0) for r in loads)
            peak = max(peak, record['running_requests'])
            record['peak_requests'] = peak
            out = subprocess.check_output(['nvidia-smi', '--query-gpu=index,utilization.gpu',
                    '--format=csv,noheader,nounits'], text=True, timeout=10)
            record['gpu_utilization'] = {i.strip(): int(v) for i, v in
                                         (line.split(',') for line in out.splitlines())}
        except Exception as exc:
            record['error'] = str(exc)[:200]
        with (ROOT/'gpu_utilization.jsonl').open('a') as stream:
            stream.write(json.dumps(record)+'\n')
        temporary = ROOT/'gpu_utilization.tmp'
        temporary.write_text(json.dumps(record, indent=2)+'\n')
        temporary.replace(ROOT/'gpu_utilization.json')
        time.sleep(15)


if __name__ == '__main__':
    main()
