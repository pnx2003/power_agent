"""Finish image preparation and resume an interrupted transfer from saved parts."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path('/cpfs01/pnx/power_agent');sys.path.insert(0,str(ROOT))
from scripts.stage_latex_image_round546 import D,SESSIONS,write

def main():
    for key in list(os.environ):
        if key.lower() in ('http_proxy','https_proxy','all_proxy'):os.environ.pop(key)
    os.environ['AGENTBAY_LOG_LEVEL']='CRITICAL'
    children=[];restarts=0
    deadline=time.time()+7200
    while time.time()<deadline:
        state=json.loads((D/'latex_shared_supervisor.json').read_text())
        pid=state['child_pid'];process=Path('/proc')/str(pid)/'stat'
        active=process.exists() and process.read_text().rsplit(')',1)[1].split()[0]!='Z'
        transfer=json.loads((D/'latex_transfer.json').read_text())
        if transfer.get('phase')=='ready':break
        if not active:
            if restarts>=2:raise RuntimeError('Shared image transfer needs inspection after three attempts')
            with (D/'latex_shared_transfer.log').open('ab') as log:
                child=subprocess.Popen([sys.executable,str(ROOT/'scripts/process_supervisor_round457.py'),
                    '--state',str(D/'latex_shared_supervisor.json'),'--',sys.executable,
                    str(ROOT/'scripts/stage_latex_shared_object_round546.py')],cwd=ROOT,
                    stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
            children.append(child);restarts+=1
        write('repair_guardian.json',dict(phase='preparing_original_images',transfer_restarts=restarts,
            shared_parts=len(list(D.glob('shared-part_*.json')))))
        time.sleep(30)
    else:raise RuntimeError('Image preparation exceeded two hours')
    from power_agent.agentbay_key_pool_round395 import install,PRIVATE
    install()
    from agentbay import AgentBay
    from loguru import logger
    logger.remove();client=AgentBay(api_key=json.loads(PRIVATE.read_text())['keys'][0])
    scala=client.get('s-04poml2b5t8tutm3j').session
    while time.time()<deadline:
        result=scala.command.run('sudo docker image inspect local/skillsbench-prepared425-python-scala-translation:latest >/dev/null 2>&1 && echo READY || true',timeout_ms=20000)
        if result.success and 'READY' in result.output:
            status=json.loads((D/'repair_status.json').read_text());status.update(at=time.time(),environment_ready=True,
                skills_images_ready=['python-scala-translation','latex-formula-extraction'],
                official_evaluation='Existing controllers continue with prepared original images')
            write('repair_status.json',{k:v for k,v in status.items() if k!='at'})
            write('repair_guardian.json',dict(phase='original_images_ready',transfer_restarts=restarts))
            for child in children:child.wait()
            return
        time.sleep(30)
    raise RuntimeError('Scala environment build still needs inspection')

if __name__=='__main__':main()
