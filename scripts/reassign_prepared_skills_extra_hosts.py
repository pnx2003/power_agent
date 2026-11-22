"""Move only never-started original Skills queue cells onto validated Qwen3.6 hosts."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

from dotenv import load_dotenv
from harbor.models.job.config import JobConfig
from scripts.run_v83_skillsbench import ROOT, MANIFEST, save
from scripts.run_tb21_v79_sampling import alive

OUTPUT = ROOT / 'artifacts/skills_prepared_extra_host_reassignment_20261012.json'
HOSTS = [148, 153, 157]


def utc():
    return datetime.now(timezone.utc).isoformat()


def concrete(cell, host):
    old = json.loads(Path(cell['config']).read_text())
    cfg = json.loads(json.dumps(old))
    name = re.sub(r'remote\d+', f'remote{host}', cfg['job_name'])
    assert name != cfg['job_name']
    cfg['job_name'] = name
    cfg['agents'][0]['concurrency_group'] = name
    cfg['agents'][0]['kwargs']['api_base'] = f'http://109.22.128.{host}:18600/v1'
    left, right = json.loads(json.dumps(old)), json.loads(json.dumps(cfg))
    for obj in (left, right):
        obj.pop('job_name')
        obj['agents'][0].pop('concurrency_group')
        obj['agents'][0]['kwargs'].pop('api_base')
    assert left == right
    JobConfig.model_validate(cfg)
    config = ROOT / 'artifacts' / f'{name}.json'
    job = ROOT / 'jobs' / name
    assert not job.exists()
    return cfg, config, job, ROOT / 'logs' / f'{name}.log'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    m = json.loads(MANIFEST.read_text())
    selected = [c for c in m['cells'] if c['status'] == 'prepared' and
                c.get('pid') is None and c['host'] in (145, 152) and
                not Path(c['job']).exists()]
    if not args.apply:
        print(json.dumps(dict(prepared_unstarted_tasks=len(selected), hosts=HOSTS,
                              actor_or_budget_changes=False, base_trials=0)))
        return
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for key in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'all_proxy'):
        os.environ.pop(key, None)
    # Require fresh served-model/tokenizer evidence before dispatching to a host.
    import urllib.request
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    evidence = []
    for host in HOSTS:
        url = f'http://109.22.128.{host}:18600'
        with opener.open(url + '/v1/models', timeout=10) as response:
            models = [x['id'] for x in json.load(response)['data']]
        with opener.open(url + '/get_model_info', timeout=10) as response:
            info = json.load(response)
        assert 'Qwen/Qwen3.6-35B-A3B' in models
        expected = '/cpfs01/pnx/models/Qwen/Qwen3.6-35B-A3B'
        assert info['model_path'] == expected and info['tokenizer_path'] == expected
        evidence.append(dict(host=host, served_models=models, model_path=info['model_path'],
                             tokenizer_path=info['tokenizer_path'], proxy_used=False))
    pid = m.get('scheduler_pid')
    if alive(pid, b'scripts.run_v83_skillsbench'):
        os.kill(pid, signal.SIGTERM)
        while alive(pid, b'scripts.run_v83_skillsbench'):
            time.sleep(.1)
    # Re-read after parent controller is dead; live actor runners remain untouched.
    m = json.loads(MANIFEST.read_text())
    rows = []
    try:
        selected = [c for c in m['cells'] if c['status'] == 'prepared' and
                    c.get('pid') is None and c['host'] in (145, 152) and
                    not Path(c['job']).exists()]
        for index, cell in enumerate(selected):
            host = HOSTS[index % len(HOSTS)]
            cfg, config, job, log = concrete(cell, host)
            config.write_text(json.dumps(cfg, indent=2) + '\n')
            original = {k: cell[k] for k in ('host', 'config', 'job', 'log')}
            cell['previous_prepared_assignment'] = original
            cell.update(host=host, config=str(config), job=str(job), log=str(log),
                        extra_host_reassignment_at=utc())
            rows.append(dict(task=cell['task'], previous=original, new_host=host,
                             new_config=str(config), new_job=str(job),
                             all_other_config_fields_equal=True))
        m['prepared_extra_host_reassignment_at'] = utc()
        m['shared_endpoint_slot_gate'] = str(ROOT / 'scripts/shared_endpoint_actor_reservations.py')
        save(m)
    finally:
        # Only the parent Skills scheduler reloads; never restart a live actor.
        with (ROOT / 'logs/v83_skillsbench_scheduler_20261011.log').open('ab') as out:
            child = subprocess.Popen([sys.executable, '-m', 'scripts.run_v83_skillsbench', '--schedule'],
                                     cwd=ROOT, env=os.environ.copy(), stdin=subprocess.DEVNULL,
                                     stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        current = json.loads(MANIFEST.read_text())
        current['scheduler_pid'] = child.pid
        save(current)
    report = dict(at=utc(), original_tasks=len(m['cells']), reassigned=len(rows),
                  changed_fields=['job_name', 'agent.concurrency_group', 'agent.kwargs.api_base',
                                  'queue host/config/job/log paths'],
                  original_actor_model_seed_guide_caps_timeouts_unchanged=True,
                  raw_results_and_costs_unchanged=True, live_actors_stopped_or_restarted=False,
                  new_base_trials=0, model_generation_calls=0, endpoint_readiness=evidence,
                  shared_atomic_cap=4, old_parent_scheduler=pid, new_parent_scheduler=child.pid,
                  assignment_order='Original prepared queue order, round robin148/153/157; no outcome selection',
                  rows=rows)
    OUTPUT.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'rows'}))


if __name__ == '__main__':
    main()
