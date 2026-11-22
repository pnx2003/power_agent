"""Promote a complete matched pilot; preserve pilot outcomes and freeze its recipe."""
import fcntl,json,os,shutil,subprocess,sys,time
from pathlib import Path
ROOT=Path('/cpfs01/pnx/power_agent');sys.path.insert(0,str(ROOT));R=ROOT/'artifacts/experiment_completion_round480_20261101';S=ROOT/'artifacts/skills_mainline_scale_round461_20261101'
from scripts.queue_skills_tuning_round416 import read,write,environment
from scripts.report_skills_mainline_scale_round461 import task_scores,comparison
PY=ROOT/'artifacts/clawarena_team_env_round305/bin/python'
def main():
 with (R/'skills_promotion.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);launched={};children={}
  while True:
   jobs=read(S/'registration.json')['jobs'];gates={}
   for j in [x for x in jobs if x['phase']=='pilot' and x['role']=='candidate']:
    required=['fixed_base','main_skills404','skills_static458','skills_static_cold458','skills_static_action458']
    if j['tag']=='qwen35':required+=['ablate_skills_no_loop404','ablate_skills_temperature_only404','ablate_skills_presence_only404','ablate_skills_no_adaptive404','ablate_skills_no_error_trigger404']
    controls=[x for x in jobs if x['tag']==j['tag'] and x['phase']=='pilot' and x['policy'] in required and x['role']=='common']
    scores=task_scores(j['folder']);checks=[dict(policy=x['policy'],**comparison(scores,task_scores(x['folder']),j['tasks'])) for x in controls]
    ok=len(controls)==len(required) and all(x['passed'] for x in checks)
    gates[j['id']]=dict(qualified=ok,checks=checks)
    if not ok or j['id'] in launched:continue
    campaign=R/'skills_full'/j['tag']/j['policy'];campaign.mkdir(parents=True,exist_ok=True)
    old=Path(j['campaign'])
    for p in old.iterdir():
     if p.name in ['jobs','plan.json','progress.json']:continue
     dest=campaign/p.name
     if not dest.exists():dest.symlink_to(p,target_is_directory=p.is_dir())
    all_jobs=[x for x in jobs if x['tag']==j['tag'] and x['policy']==j['policy'] and x['role']=='candidate'];tasks=list(dict.fromkeys(t for x in sorted(all_jobs,key=lambda x:['pilot','confirmation','full'].index(x['phase'])) for t in x['tasks']))
    if len(tasks)!=81:continue
    plan=read(old/'plan.json');plan['tasks']['skillsbench']=tasks;write(campaign/'plan.json',plan)
    folder=campaign/'jobs'/Path(j['folder']).name;folder.mkdir(parents=True,exist_ok=True)
    spec=dict(j,campaign=str(campaign),folder=str(folder),tasks=tasks,planned=81,warm_pool_only=False,port=38500+len(launched))
    if j['tag']=='qwen36':spec.update(endpoint='http://109.22.128.141:8000',endpoints=['http://109.22.128.141:8000'])
    write(folder/'spec.json',spec)
    # Reuse every valid pilot result; allocate workers only for the remaining tasks.
    previous=Path(j['folder']);valid={x['task']:x for x in read(previous/'manifest.json')['rows'] if x.get('valid')};templates={x['task']:x for x in read(campaign/'skills_template.json')};rows=[]
    for task in tasks:
     if task in valid:rows.append(valid[task]);continue
     row={k:templates[task][k] for k in ['task','task_path','cpus','memory_mb','agent_timeout_sec','verifier_timeout_sec']};row.update(arm='thought05',phase='queued',valid=False,reward=None,attempts=[],attempt_limit=3);rows.append(row)
    write(folder/'manifest.json',dict(run=str(folder),rows=rows));shutil.copyfile(previous/'progress.json',folder/'progress.json');(folder/'private').mkdir(exist_ok=True)
    shutil.copyfile(previous/'private/network_proxy_round315.json',folder/'private/network_proxy_round315.json');(folder/'private/network_proxy_round315.json').chmod(0o600)
    for name in ['runtime','runtime.tar.gz','tasks.tar.gz','tasks_repair_round320.tar.gz','official_agent_runtime_round320.tar.gz','environment_overrides_round320']:
     if not (folder/name).exists():(folder/name).symlink_to((previous/name).resolve(),target_is_directory=(previous/name).is_dir())
    write(folder/'retry_controller_round315.json',dict(workers={}))
    write(folder/'reuse_pilot.json',dict(folder=j['folder'],scores=scores))
    with (folder/'supervisor.log').open('a') as log:
     p=subprocess.Popen([str(PY),str(ROOT/'scripts/process_supervisor_round457.py'),'--state',str(folder/'supervisor.json'),'--',str(PY),str(ROOT/'scripts/run_skills_mainline_scale_round461.py'),'--job',str(folder/'spec.json')],cwd=ROOT,env=environment(),stdin=subprocess.DEVNULL,stdout=log,stderr=log)
    children[j['id']]=p;launched[j['id']]=dict(pid=p.pid,folder=str(folder),checks=checks)
   for k,p in list(children.items()):
    if p.poll() is not None:del children[k]
   write(R/'skills_promotion_status.json',dict(at=time.time(),gates=gates,launched=launched));time.sleep(30)
if __name__=='__main__':main()
