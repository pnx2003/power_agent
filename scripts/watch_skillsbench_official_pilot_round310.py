"""Collect the two official pilot trials and release the registered full sweep."""
from datetime import datetime,timezone
import json,os,shlex,tarfile,time
from pathlib import Path
from agentbay import AgentBay
from dotenv import load_dotenv
from loguru import logger
logger.remove()
ROOT=Path('/cpfs01/pnx/power_agent');D=ROOT/'artifacts/skillsbench_official_round310_20261019'
load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env');client=AgentBay();session=client.get(json.loads((D/'vm_probe.json').read_text())['session_id']).session
results={};deadline=time.monotonic()+3600
while time.monotonic()<deadline and len(results)<2:
    for arm in ('base','thought05'):
        if arm in results:continue
        remote=f'/tmp/skillsbench-official/jobs/{arm}-3d-scan-calc-responses'
        res=session.command.run('if test -f '+remote+'.rc; then cat '+remote+'.rc; else echo RUNNING; fi',timeout_ms=15000)
        if (res.stdout or '').strip()=='RUNNING':continue
        local=D/'pilot'/arm;local.mkdir(parents=True,exist_ok=True)
        cmd='sudo sh -c '+shlex.quote('mkdir -p '+remote+'; cp '+remote+'.log '+remote+'/runner.log; tar -czf '+remote+'.tar.gz -C '+remote+' .; chmod 644 '+remote+'.tar.gz')
        session.command.run(cmd,timeout_ms=60000)
        transfer=session.file_system.download_file(remote_path=remote+'.tar.gz',local_path=str(local/'artifacts.tar.gz'))
        if not transfer.success:raise RuntimeError('Pilot collection failed')
        with tarfile.open(local/'artifacts.tar.gz') as tar:tar.extractall(local/'artifacts',filter='data')
        official=[]
        for path in (local/'artifacts').rglob('result.json'):
            obj=json.loads(path.read_text())
            if obj.get('task_name')=='3d-scan-calc' or obj.get('rewards') is not None:official.append(obj)
        obj=official[-1] if official else {};rewards=obj.get('rewards') or {};reward=rewards.get('reward')
        if reward is None and len(rewards)==1:reward=next(iter(rewards.values()))
        valid=isinstance(reward,(int,float)) and 0<=reward<=1 and not obj.get('verifier_error')
        results[arm]=dict(valid=valid,reward=reward if valid else None,error=obj.get('error') or obj.get('verifier_error'),official_artifacts=str(local/'artifacts'),official_result=obj)
        (local/'outcome.json').write_text(json.dumps(results[arm],ensure_ascii=False,indent=2)+'\n')
    (D/'pilot_status.json').write_text(json.dumps(dict(at=datetime.now(timezone.utc).isoformat(),completed=list(results),results=results),ensure_ascii=False,indent=2)+'\n')
    if len(results)<2:time.sleep(20)
if len(results)==2 and all(r['valid'] for r in results.values()):
    (D/'pilot_protocol_passed.json').write_text(json.dumps(dict(at=datetime.now(timezone.utc).isoformat(),trials=results),ensure_ascii=False,indent=2)+'\n')
else:
    (D/'pilot_needs_repair.json').write_text(json.dumps(dict(at=datetime.now(timezone.utc).isoformat(),results=results),ensure_ascii=False,indent=2)+'\n')
