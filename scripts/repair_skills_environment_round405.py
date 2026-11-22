"""Patch future SkillsBench builds on existing workers, without restarting jobs."""
import concurrent.futures
import contextlib
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
OUT=ROOT/'artifacts/skills_environment_repair_round405_20261027'

def main():
    OUT.mkdir(exist_ok=True,parents=True)
    from dotenv import load_dotenv
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    from loguru import logger
    logger.disable('agentbay')
    from power_agent.agentbay_key_pool_round395 import install
    install()
    from agentbay import AgentBay
    work={}
    for campaign in ['skills_resume_round389_20261027','paper_baselines_round402_20261027',
                     'glm_baselines_round403_20261027','main_ablation_round404_20261027']:
        for p in (ROOT/'artifacts'/campaign).glob('**/retry_controller_round315.json'):
            if any(x in p.parts for x in ['vm_predecessor','fresh_worker_origin']):continue
            try:d=json.loads(p.read_text())
            except (ValueError,FileNotFoundError):continue
            for worker,row in d.get('workers',{}).items():
                if row.get('session_id') and row.get('phase') in ['running','ready','installing','failed','finished']:
                    work[row['session_id']]=dict(session_id=row['session_id'],worker=worker,controller=str(p))
    source=(ROOT/'scripts/skills_build_transports_round398.py').read_text()
    def patch(item):
        result=dict(item,at=time.time())
        try:
            session=AgentBay().get(item['session_id']).session
            if session is None:raise RuntimeError('Worker session unavailable')
            response=session.file_system.write_file('/tmp/skills-build-transports-round398.py',source)
            if not response.success:raise RuntimeError('Could not upload transport repair')
            r=session.command.run('sudo python3 /tmp/skills-build-transports-round398.py',timeout_ms=60000)
            result.update(success=bool(r.success and r.exit_code==0),stdout=(r.stdout or '')[-3000:],error=(r.stderr or '')[-500:])
            if result['success']:
                # Verify HTTPS apt metadata inside a disposable container using
                # an already cached base image. Never touch experiment containers.
                if 'skillsbench_calibration_actor' in item['controller']:
                    cmd="sudo docker run --rm --network host -e https_proxy=http://127.0.0.1:18831 -v /etc/ssl/certs/ca-certificates.crt:/etc/ssl/certs/ca-certificates.crt:ro local/skillsbench-citation-check:latest python3 -c \"import urllib.request; r=urllib.request.urlopen('https://archive.ubuntu.com/ubuntu/dists/noble/InRelease',timeout=20); print('TLS_APT_METADATA_OK',r.status,r.read(16))\""
                    v=session.command.run(cmd,timeout_ms=30000)
                    result.update(tls_canary_ok=bool(v.success and v.exit_code==0),tls_canary_output=((v.stdout or '')+(v.stderr or ''))[-1200:])
        except Exception as e:result.update(success=False,error=str(e)[-600:])
        print(json.dumps(dict(worker=item['worker'],success=result.get('success'),tls_canary_ok=result.get('tls_canary_ok'))),flush=True)
        return result
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results=list(pool.map(patch,work.values()))
    (OUT/'live_worker_repair.json').write_text(json.dumps(dict(at=time.time(),workers=results),indent=2))
    print('PATCHED',sum(r.get('success',False) for r in results),'OF',len(results),flush=True)

if __name__=='__main__':main()
