"""Fixed 12-task exploratory pilot: concurrent control + two anchor variants."""
import fcntl
import json
import os
from pathlib import Path
import random
import shutil
import socket
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from power_agent.skills_anchor_profiles_round414 import ANCHORS
from scripts.shared_endpoint_actor_reservations import process_live

RUN=ROOT/'artifacts/skills_anchor_round414_20261029'
REFERENCE=ROOT/'artifacts/skills_resume_round389_20261027/local'
PY=ROOT/'artifacts/clawarena_team_env_round305/bin/python'


def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(data,ensure_ascii=False,indent=2));temp.replace(path)


def prepare():
    if (RUN/'registration.json').exists():return json.loads((RUN/'registration.json').read_text())
    RUN.mkdir(parents=True,exist_ok=True)
    plan=json.loads((REFERENCE/'plan.json').read_text())
    template=json.loads((REFERENCE/'skills_template.json').read_text())
    rows={r['task']:r for r in template}
    cached=['3d-scan-calc','citation-check','bike-rebalance','ada-bathroom-plan-repair',
            'azure-bgp-oscillation-route-leak','civ6-adjacency-optimizer']
    others=sorted(t for t in plan['tasks']['skillsbench'] if t not in cached
        and rows[t]['agent_timeout_sec']<=1800)
    random.Random(414).shuffle(others)
    tasks=cached+others[:6]
    random.Random(415).shuffle(tasks)
    # Independent copies: capacity/source edits must never alter a live snapshot.
    for name in ['gateway_source','terminal_source']:
        shutil.copytree(REFERENCE/name,RUN/name,symlinks=True,
                        ignore=shutil.ignore_patterns('__pycache__'),dirs_exist_ok=True)
    source=RUN/'gateway_source'
    shutil.copyfile(ROOT/'power_agent/skills_anchor_profiles_round414.py',source/'power_agent/skills_anchor_profiles_round414.py')
    module=source/'power_agent/progress_sampling_round355.py'
    with module.open('a') as f:
        f.write('\n# Separately registered low-anchor pilot\nimport sys as _sys414\n'
            'from power_agent.skills_anchor_profiles_round414 import install as _install414\n'
            '_install414(_sys414.modules[__name__])\n')
    for name in ['assets','inventory.json','environment_overrides_round390']:
        target=RUN/name
        if not target.exists() and (REFERENCE/name).exists():target.symlink_to(REFERENCE/name)
    plan.update(tasks=dict(plan['tasks'],skillsbench=tasks),default_seed=222,
        method='anchor_control414',controls=list(ANCHORS)[1:],automatic_replication=False,
        selection='Exploratory benchmark subset; not an independent held-out evaluation.')
    write(RUN/'plan.json',plan);write(RUN/'skills_template.json',[rows[t] for t in tasks])
    write(RUN/'endpoint_capacity.json',dict(endpoint_caps={'127.0.0.1:18600':12}))
    registration=dict(at=time.time(),model=plan['model'],seed=222,tasks=tasks,
        selection_rule='All six preloaded image tasks plus six tasks sampled with seed414 from remaining public agent budgets<=1800s; order seed415. No reward-based selection.',
        scope='Exploratory on benchmark tasks, not held-out confirmation',
        policies={k:dict(temperature=v[0],presence_penalty=v[1]) for k,v in ANCHORS.items()},
        workers_per_arm=2,physical_shared_cap=12,total_trials=36,
        recovery_unchanged=['feedback_mode','errors','loops','window','adaptive','action_mode','recovery temperature/presence schedule'],
        official_budgets_and_prompts_unchanged=True,existing_results_untouched=True)
    write(RUN/'registration.json',registration)
    return registration


def main():
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');args=parser.parse_args()
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/'queue.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return
        registration=prepare()
        if args.prepare:
            print(json.dumps(registration,ensure_ascii=False,indent=2));return
        active={}
        for p in Path('/proc').glob('[0-9]*/cmdline'):
            try:a=p.read_bytes().split(b'\0')
            except OSError:continue
            if str(ROOT/'scripts/run_skills_anchor_round414.py').encode() not in a or str(RUN).encode() not in a:continue
            if b'--policy' in a:active[a[a.index(b'--policy')+1].decode()]=int(p.parent.name)
        last={}
        while True:
            for name,pid in list(active.items()):
                if not process_live(pid):del active[name];last[name]=time.time()
            results=[]
            for index,policy in enumerate(k for k in ANCHORS if k!='anchor_control414'):
                folder=RUN/'jobs'/f'skillsbench_{policy}_s222';p=folder/'manifest.json'
                rows=json.loads(p.read_text())['rows'] if p.exists() else []
                v=[r for r in rows if r.get('valid')]
                results.append(dict(policy=policy,valid=len(v),planned=12,
                    mean=sum(r['reward'] for r in v)/len(v) if v else None,pid=active.get(policy)))
                if len(v)==12 or policy in active or time.time()-last.get(policy,0)<60:continue
                env=dict(os.environ,PAPER_BASELINES_ACTIVE_QUEUE='round402',AGENTBAY_KEY_SOFT_CAP='64',
                         AGENTBAY_KEY_IDS=['9a2e2d,94825e','f16e72,600b0c','580916,798cc7'][index])
                for k in list(env):
                    if k.lower() in ['http_proxy','https_proxy','all_proxy']:env.pop(k)
                command=[str(PY),'-u',str(ROOT/'scripts/run_skills_anchor_round414.py'),
                    '--model','Qwen/Qwen3.5-35B-A3B','--run-dir',str(RUN),'--benchmark','skillsbench',
                    '--policy',policy,'--seed','222','--endpoints','http://127.0.0.1:18600',
                    '--concurrency','2','--per-endpoint-cap','12','--gateway-port',str(21420+index)]
                with (RUN/(policy+'.log')).open('a') as log:
                    child=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,
                        stdout=log,stderr=log,start_new_session=True)
                active[policy]=child.pid
            write(RUN/'status.json',dict(at=time.time(),host=socket.gethostname(),pid=os.getpid(),
                phase='finished' if all(r['valid']==12 for r in results) else 'running',jobs=results,
                physical_shared_cap=12))
            if all(r['valid']==12 for r in results):return
            time.sleep(20)


if __name__=='__main__':main()
