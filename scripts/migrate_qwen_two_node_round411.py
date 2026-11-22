"""Move only retired-backend controllers; retain valid scores and VM relays."""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from power_agent.qwen_two_node_round411 import endpoints, retired

RUN=ROOT/'artifacts/qwen_two_node_round411_20261029'


def processes():
    result={}
    for path in Path('/proc').glob('[0-9]*'):
        try:
            argv=[x.decode(errors='replace') for x in (path/'cmdline').read_bytes().split(b'\0') if x]
            stat=(path/'stat').read_text().rsplit(')',1)[1].split()
            result[int(path.name)]=(int(stat[1]),argv)
        except OSError:pass
    return result


def option(argv,name):
    return argv[argv.index(name)+1] if name in argv else None


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--apply',action='store_true');args=parser.parse_args()
    RUN.mkdir(parents=True,exist_ok=True)
    table=processes();roots={};masters=[];historical=False
    for pid,(_,argv) in table.items():
        scripts=[Path(a).name for a in argv if a.endswith('.py')]
        if any(name in scripts for name in ['supervise_completion_round407.py',
                'queue_skills_completion_round407.py','queue_paper_baselines_round402.py']):
            masters.append(pid);continue
        directory=option(argv,'--run-dir');policy=option(argv,'--policy')
        selected=any(retired(e) for e in (option(argv,'--endpoints') or '').split(','))
        if selected and directory and policy and any(n in scripts for n in [
                'run_skills_resume_round389.py','run_main_ablation_round404.py']):
            bench=option(argv,'--benchmark');seed=option(argv,'--seed')
            roots[pid]=Path(directory)/'jobs'/f'{bench}_{policy}_s{seed}'
        if 'run_paper_baselines_round402.py' in scripts and option(argv,'--job'):
            job_path=Path(option(argv,'--job'));job=json.loads(job_path.read_text())
            if any(retired(e) for e in job.get('endpoints',[job.get('endpoint','')])):
                roots[pid]=job_path.parent
        if 'complete_historical_base_round407.py' in scripts:
            masters.append(pid);historical=True
    descendants=set(roots)
    while True:
        more={pid for pid,(parent,_) in table.items() if parent in descendants}
        if more<=descendants:break
        descendants|=more
    actors=[];stop=[];relays=[]
    for pid in descendants:
        argv=table[pid][1]
        if any('chisel' in a or a.endswith('/skillsbench_relay_worker_round310.py') for a in argv):
            relays.append(pid)
        elif any(a.endswith('/terminal_trial_entry_round335.py') for a in argv):actors.append(pid)
        else:stop.append(pid)
    report=dict(at=time.time(),controllers={str(p):str(f.relative_to(ROOT)) for p,f in roots.items()},
                masters=masters,stopped_local_processes=sorted(stop),
                interrupted_retired_backend_trials=actors,preserved_relay_processes=len(relays))
    (RUN/'migration_plan.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)
    if not args.apply:return
    folders=set(roots.values());before={}
    for folder in folders:
        for name in ['manifest.json','terminal_manifest.json','terminal_scores.json','retry_controller_round315.json']:
            path=folder/name
            if path.exists():
                target=RUN/'before'/folder.relative_to(ROOT)/name
                target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(path,target)
        path=folder/'manifest.json'
        if path.exists():before[str(folder)]= {r['task']:r.get('reward') for r in json.loads(path.read_text())['rows'] if r.get('valid')}
        path=folder/'terminal_scores.json'
        if path.exists():before[str(folder)]=json.loads(path.read_text())['scores']
    (RUN/'valid_scores_before.json').write_text(json.dumps(before,indent=2))
    for pid in masters:
        try:os.kill(pid,signal.SIGTERM)
        except ProcessLookupError:pass
    # SIGINT lets Harbor cancel and clean up actors whose model service is gone.
    for pid in actors:
        try:os.kill(pid,signal.SIGINT)
        except ProcessLookupError:pass
    for pid in sorted(stop,reverse=True):
        try:os.kill(pid,signal.SIGTERM)
        except ProcessLookupError:pass
    time.sleep(3)
    # Every writer uses the same local /tmp admission registry. Configure the
    # same cap in frozen sources' existing capacity files as well.
    cap_paths=[ROOT/'artifacts/progress_confirmation_round375_20261025/supplement_priority_round381.json']
    for directory in [ROOT/'artifacts/skills_resume_round389_20261027/local',
                      ROOT/'artifacts/skills_resume_round389_20261027/remote',
                      ROOT/'artifacts/main_ablation_round404_20261027/local/campaign',
                      ROOT/'artifacts/main_ablation_round404_20261027/node189/campaign']:
        cap_paths.append(directory/'endpoint_capacity.json')
    for path in cap_paths:
        data=json.loads(path.read_text()) if path.exists() else {}
        data.setdefault('endpoint_caps',{})['127.0.0.1:18600']=12
        temp=path.with_suffix('.round411.tmp');temp.write_text(json.dumps(data,indent=2));temp.replace(path)
    commands=[['/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python','-u',str(ROOT/'scripts/supervise_completion_round407.py')]]
    if historical:commands.append([str(ROOT/'artifacts/clawarena_team_env_round305/bin/python'),'-u',str(ROOT/'scripts/complete_historical_base_round407.py')])
    launched=[]
    for command in commands:
        env=dict(os.environ)
        for name in list(env):
            if name.lower() in ['http_proxy','https_proxy','all_proxy']:env.pop(name)
        with (RUN/(Path(command[-1]).stem+'.log')).open('a') as log:
            child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=log,
                stdin=subprocess.DEVNULL,start_new_session=True)
        launched.append(dict(script=Path(command[-1]).name,pid=child.pid))
    report.update(applied_at=time.time(),launched=launched,physical_request_cap=12,
                  node189='existing independent queue retained',glm='unchanged')
    (RUN/'migration_applied.json').write_text(json.dumps(report,indent=2))
    print('Applied migration; existing valid scores and remote Skills attempts retained.',flush=True)


if __name__=='__main__':main()
