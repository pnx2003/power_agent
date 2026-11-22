"""Resume incomplete extra-host ablations while either temporary Qwen server lives."""
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.request
ROOT=Path('/cpfs01/pnx/power_agent')
RUN=ROOT/'artifacts/skills_resume_round389_20261027/remote'
HOSTS=['http://109.22.128.147:18600','http://109.22.128.160:18600']
POLICIES={'ablate_adaptive_strength':19705,'ablate_precision_action':19706}
OPENER=urllib.request.build_opener(urllib.request.ProxyHandler({}))
def ready(host):
    try:
        with OPENER.open(host+'/model_info',timeout=3) as r:
            return Path(json.load(r).get('model_path','')).name=='Qwen3.5-35B-A3B'
    except Exception:return False
def alive(pid):
    try:return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[0]!='Z'
    except FileNotFoundError:return False
def main():
    controllers={r['policy']:r for r in json.loads((RUN/'extra_hosts_controllers_round394.json').read_text())}
    env=dict(os.environ,AGENTBAY_API_KEY=json.loads(Path('/cpfs01/pnx/.codex_lhy/agentbay_secondary_round394.json').read_text())['api_key'],SKILLSBENCH_VM_POOL=str(RUN/'secondary_vm_pool_round394.json'))
    for key in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy']:env.pop(key,None)
    while True:
        hosts=[host for host in HOSTS if ready(host)]
        status=dict(at=dt.datetime.now(dt.timezone.utc).isoformat(),ready_hosts=hosts,jobs={})
        done=True
        for policy,port in POLICIES.items():
            folder=RUN/'jobs'/f'skillsbench_{policy}_s111'
            p=folder/'manifest.json';rows=json.loads(p.read_text())['rows'] if p.exists() else []
            valid=sum(bool(r.get('valid')) for r in rows if r['arm']=='thought05')
            complete=valid==81
            done=done and complete
            controller=controllers[policy]
            running=alive(controller['pid'])
            status['jobs'][policy]=dict(valid=valid,planned=81,controller_alive=running,pid=controller['pid'])
            if complete or running or not hosts:continue
            # A fresh batch adopts preserved VM/runtime state and only queues
            # infrastructure-missing outcomes, including after a host disappears.
            args=[str(ROOT/'artifacts/clawarena_team_env_round305/bin/python'),'-u',str(ROOT/'scripts/run_skills_resume_round389.py'),'--model','Qwen/Qwen3.5-35B-A3B','--run-dir',str(RUN),'--benchmark','skillsbench','--policy',policy,'--seed','111','--endpoints',','.join(hosts),'--concurrency','12','--per-endpoint-cap','12','--gateway-port',str(port)]
            with Path(controller['log']).open('a') as log:
                child=subprocess.Popen(args,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            controller['pid']=child.pid
            (RUN/'extra_hosts_controllers_round394.json').write_text(json.dumps(list(controllers.values()),indent=2))
        p=RUN/'extra_hosts_status_round394.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(status,indent=2));tmp.replace(p)
        if done:return
        time.sleep(60)
if __name__=='__main__':main()
