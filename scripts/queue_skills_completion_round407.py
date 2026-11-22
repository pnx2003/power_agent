"""Resume missing Qwen Skills results on the surviving local service."""
import fcntl,json,os
from pathlib import Path
import socket,subprocess,time,urllib.request

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'artifacts/urgent_completion_round407_20261029'
PY=ROOT/'artifacts/clawarena_team_env_round305/bin/python'
ENDPOINTS=['http://127.0.0.1:18600']
OPENER=urllib.request.build_opener(urllib.request.ProxyHandler({}))

def ready(endpoint):
    try:
        with OPENER.open(endpoint+'/model_info',timeout=3) as r:d=json.load(r)
        return Path(d.get('model_path','')).name=='Qwen3.5-35B-A3B'
    except OSError:return False

def main():
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/'skills.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        jobs=[('local',p) for p in ['ablate_error_types','fixed_t080_p050','fixed_explore','typed_adaptive_stall']]
        jobs += [('remote',p) for p in ['ablate_adaptive_strength','ablate_precision_action','typed_no_loop']]
        class Adopted:
            def __init__(self,pid):self.pid=pid
            def poll(self):
                try:return 0 if Path(f'/proc/{self.pid}/stat').read_text().rsplit(')',1)[1].split()[0]=='Z' else None
                except FileNotFoundError:return 0
        active={};attempts={};last={}
        for proc in Path('/proc').glob('[0-9]*/cmdline'):
            try:argv=proc.read_bytes().split(b'\0')
            except OSError:continue
            if not any(x.endswith(b'/run_skills_resume_round389.py') for x in argv):continue
            for role,policy in jobs:
                directory=str(ROOT/'artifacts/skills_resume_round389_20261027'/role).encode()
                if directory in argv and policy.encode() in argv:
                    child=Adopted(int(proc.parent.name))
                    if child.poll() is None:active[role+':'+policy]=child
        while True:
            endpoints=[e for e in ENDPOINTS if ready(e)]
            for key,child in list(active.items()):
                if child.poll() is not None:del active[key];last[key]=time.time()
            stats=[]
            for index,(role,policy) in enumerate(jobs):
                directory=ROOT/'artifacts/skills_resume_round389_20261027'/role
                folder=directory/'jobs'/f'skillsbench_{policy}_s111'
                p=folder/'manifest.json';rows=json.loads(p.read_text())['rows'] if p.exists() else []
                valid=sum(bool(r.get('valid')) for r in rows);key=role+':'+policy
                stats.append(dict(policy=policy,valid=valid,planned=81,pid=active[key].pid if key in active else None))
                if valid==81 or key in active or not endpoints or len(active)>=7 or time.time()-last.get(key,0)<60:continue
                # A live coordinator owns the manifest. Never start a second writer.
                with (folder/'coordinator.lock').open('a') as joblock:
                    try:fcntl.flock(joblock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:continue
                env=dict(os.environ,PAPER_BASELINES_ACTIVE_QUEUE='round402',AGENTBAY_KEY_SOFT_CAP='64',
                    AGENTBAY_KEY_IDS=','.join(['9a2e2d','94825e','f16e72'] if index%2==0 else ['600b0c','580916','798cc7']))
                for k in list(env):
                    if k.lower() in ['http_proxy','https_proxy','all_proxy']:env.pop(k)
                command=[str(PY),'-u',str(ROOT/'scripts/run_skills_resume_round389.py'),'--model','Qwen/Qwen3.5-35B-A3B',
                    '--run-dir',str(directory),'--benchmark','skillsbench','--policy',policy,'--seed','111',
                    '--endpoints',','.join(endpoints),'--concurrency',str(min(12,max(2,81-valid))),
                    '--per-endpoint-cap','12','--gateway-port',str(21200+index)]
                with (RUN/(policy+'.log')).open('a') as log:
                    active[key]=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=log,
                        stdin=subprocess.DEVNULL,start_new_session=True)
                attempts[key]=attempts.get(key,0)+1
                print('RESUME',policy,'missing',81-valid,'PID',active[key].pid,flush=True)
            (RUN/'skills_status.json').write_text(json.dumps(dict(at=time.time(),host=socket.gethostname(),
                pid=os.getpid(),ready=endpoints,jobs=stats,attempts=attempts),indent=2))
            if all(j['valid']==81 for j in stats):return
            time.sleep(20)

if __name__=='__main__':main()
