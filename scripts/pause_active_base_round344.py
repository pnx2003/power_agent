"""Checkpoint an explicitly paused Base batch without turning interruptions into zeros."""
import concurrent.futures
import json
import os
from pathlib import Path
import signal
import time

for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY'):
    os.environ.pop(key,None)
from dotenv import load_dotenv
from agentbay import AgentBay
from loguru import logger
logger.remove()

ROOT=Path('/cpfs01/pnx/power_agent')
R=ROOT/'artifacts/research_supplement_round326_20261021'
D=R/'jobs/03_skillsbench_fixed_base_s111'
AUDIT=R/'analysis_round344'


def stop_attempt(row):
    attempts=sorted((D/'trials'/row['arm']/row['task']).glob('attempt*/launch.json'),
                    key=lambda p:int(p.parent.name.removeprefix('attempt')))
    if not attempts:return dict(task=row['task'],stopped=False,reason='No launch record')
    path=attempts[-1];launch=json.loads(path.read_text());pid=launch['remote_pid'].strip()
    assert pid.isdigit()
    try:
        session=AgentBay().get(launch['session_id']).session
        result=session.command.run('unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY\n'
            'sudo kill -TERM -- -'+pid+' 2>/dev/null || true\n'
            'sudo docker ps -aq | xargs -r sudo docker rm -f >/dev/null 2>&1\n',timeout_ms=30000)
        return dict(task=row['task'],stopped=bool(result.success),exit_code=result.exit_code,
                    launch=str(path),session_id=launch['session_id'])
    except Exception as exc:
        return dict(task=row['task'],stopped=False,error_type=type(exc).__name__,launch=str(path))


def main():
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY'):
        os.environ.pop(key,None)
    manifest=json.loads((D/'manifest.json').read_text())
    (AUDIT/'manifest_before_pause.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    running=[r for r in manifest['rows'] if r['phase']=='running']
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
        stopped=list(pool.map(stop_attempt,running))
    (AUDIT/'remote_stop_receipts.json').write_text(json.dumps(stopped,indent=2)+'\n')
    # Controller was SIGSTOP'ed before this script, so no manifest writes race.
    os.kill(589384,signal.SIGKILL)
    for row in manifest['rows']:
        if row['phase']=='queued':row.update(phase='deferred',admission_reason='User paused Base; dynamic methods first.')
        elif row['phase']=='running':
            local=D/'trials'/row['arm']/row['task']/f"attempt{len(row.get('attempts',[]))+1}"
            final=local/'outcome.json'
            outcome=json.loads(final.read_text()) if final.exists() else None
            if outcome and outcome.get('valid'):
                row.setdefault('attempts',[]).append(outcome);row.update(phase='terminal',**outcome)
                continue
            interrupted=dict(valid=False,reward=None,error='User explicitly paused Base to prioritize dynamic method tuning.',
                process_exit='user_paused',attempt_directory=str(local),test_summary=None,test_pass_fraction=None)
            row.setdefault('attempts',[]).append(interrupted)
            row.update(phase='deferred',**interrupted)
            local.mkdir(exist_ok=True,parents=True)
            (local/'paused_round344.json').write_text(json.dumps(interrupted,indent=2)+'\n')
    manifest['admission_paused_round344']=dict(at=time.time(),all_base_paused=True,unknown_not_zero=True)
    temp=D/'manifest.pause344.tmp';temp.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n');temp.replace(D/'manifest.json')
    # These relay consumers belong only to the paused batch. Keep VM download
    # tunnels and caches available to the following method experiments.
    killed=[]
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            argv=path.read_bytes().split(b'\0')
            if not any(a.endswith(b'/skillsbench_relay_worker_round310.py') for a in argv):continue
            config=Path(os.fsdecode(argv[argv.index(b'--config')+1]))
            if config.parent==D/'private':os.kill(int(path.parent.name),signal.SIGTERM);killed.append(int(path.parent.name))
        except (FileNotFoundError,ProcessLookupError):pass
    receipt=dict(at=time.time(),valid_preserved=sum(bool(r.get('valid')) for r in manifest['rows']),
        deferred=sum(r['phase']=='deferred' for r in manifest['rows']),remote_trials=len(running),
        remote_stopped=sum(r['stopped'] for r in stopped),relay_consumers_stopped=killed,unknown_not_zero=True)
    (AUDIT/'base_paused.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':main()
