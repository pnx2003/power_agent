"""Refill recorded v82 errors, sharing the original two-worker host capacity."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from harbor.models.job.config import JobConfig
from scripts.run_tb21_v79_sampling import ROOT, RUNNER, alive
from scripts.run_tb21_v82_full89 import MANIFEST as FULL, RESULTS, status

MANIFEST = ROOT/'artifacts/v82_error_refill_20261010.json'
SOURCE = ROOT/'artifacts/v82_error_refill_source_20261010'

def save(m):
    tmp = MANIFEST.with_suffix('.tmp')
    tmp.write_text(json.dumps(m, indent=2)+'\n')
    tmp.replace(MANIFEST)

def prepare():
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text())
    full = json.loads(FULL.read_text())
    report = json.loads(RESULTS.read_text())
    shutil.copytree(full['source_snapshot'], SOURCE)
    envfile = SOURCE/'power_agent/rotating_mirror_environment.py'
    envfile.write_text(envfile.read_text()+'''

class RefillAgentBayEnvironment(RotatingMirrorAgentBayEnvironment):
    async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):
        result = await super().exec(command, cwd=cwd, env=env,
                                    timeout_sec=timeout_sec, user=user)
        error = (result.stderr or '') + (result.stdout or '')
        if (cwd is None and result.return_code and 'OCI runtime exec failed' in error
                and 'chdir to cwd' in error and 'no such file or directory' in error):
            # OCI failed before starting the command; safe to retry from root.
            return await super().exec(command, cwd='/', env=env,
                                      timeout_sec=timeout_sec, user=user)
        return result
''')
    cells = []
    for row in report['task_results']:
        if not row['exception']:
            continue
        original = next(c for c in full['reused_cells']+full['cells']
                        if c['arm']==row['arm'] and c['host']==row['host'] and row['task'] in c['tasks'])
        config = json.loads(Path(original['config']).read_text())
        name = f"tb21-v82-refill-{row['arm']}-{row['task']}-remote{row['host']}-20261010"
        config['job_name'] = name
        config['datasets'][0]['task_names'] = [row['task']]
        config['agents'][0]['concurrency_group'] = name
        config['environment']['import_path'] = 'power_agent.rotating_mirror_environment:RefillAgentBayEnvironment'
        config['environment']['kwargs']['pull_stall_timeout_sec'] = 1800
        assert config['agents'][0]['override_timeout_sec'] == 7200
        assert config['verifier']['override_timeout_sec'] is None
        JobConfig.model_validate(config)
        path = ROOT/'artifacts'/f'{name}.json'
        path.write_text(json.dumps(config, indent=2)+'\n')
        cells.append(dict(arm=row['arm'], host=row['host'], seed=original['seed'],
            tasks=[row['task']], expected_tasks=1, original_result=row['result'],
            original_exception=row['exception']['exception_type'], config=str(path),
            job=str(ROOT/'jobs'/name), log=str(ROOT/'logs'/f'{name}.log'),
            status='prepared', pid=None))
    m=dict(created_at=datetime.now(timezone.utc).isoformat(), status='queued',
        source_snapshot=str(SOURCE), cells=cells, concurrency_per_host=2,
        changes=['Image pull inactivity timeout 600 -> 1800 seconds; overall image timeout unchanged.',
                 'Retry OCI command-not-started missing default cwd from /; no filesystem recreation.'],
        preserved='Frozen v82 actor, MH kernel, experience, seed, host, agent and verifier budgets.')
    save(m)
    return m

def schedule():
    m=json.loads(MANIFEST.read_text())
    while True:
        full=json.loads(FULL.read_text())
        for c in m['cells']:
            if c['status']=='running' and not alive(c['pid']):
                c['status']='finished' if list(Path(c['job']).glob('*/result.json')) else 'stopped_incomplete'
            active=sum(x['host']==c['host'] and alive(x.get('pid'))
                       for x in full['cells']+m['cells'])
            if c['status']!='prepared' or active>=2:
                continue
            assert not Path(c['job']).exists(), 'Refill job already exists'
            with Path(c['log']).open('ab') as out:
                p=subprocess.Popen(['bash',str(RUNNER),'--config-plan',c['config'],'--run'],
                    cwd=ROOT, env=dict(os.environ,V78_SOURCE_SNAPSHOT=m['source_snapshot']),
                    stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
            c.update(status='running',pid=p.pid,launched_at=datetime.now(timezone.utc).isoformat())
            save(m)
            print(json.dumps(dict(task=c['tasks'][0],arm=c['arm'],host=c['host'],pid=p.pid)),flush=True)
        done=all(c['status'] in ('finished','stopped_incomplete') for c in m['cells'])
        m.update(status='finished' if done else 'queued_or_running',updated_at=datetime.now(timezone.utc).isoformat())
        save(m)
        if done:
            status()
            return
        time.sleep(30)

if __name__=='__main__':
    if '--schedule' in sys.argv:
        schedule()
    else:
        m=prepare()
        if not alive(m.get('scheduler_pid'),b'scripts.run_tb21_v82_error_refill'):
            with (ROOT/'logs/v82_error_refill_scheduler_20261010.log').open('ab') as out:
                p=subprocess.Popen([sys.executable,'-m','scripts.run_tb21_v82_error_refill','--schedule'],
                    cwd=ROOT,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
            m['scheduler_pid']=p.pid
            save(m)
        print(json.dumps(dict(manifest=str(MANIFEST),scheduler_pid=m['scheduler_pid'],queued=len(m['cells']))))
