"""Register complete fixed-seed controls for the remaining two benchmarks."""
import copy,json,os,subprocess,time
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');P=R/'artifacts/qwen35_evidence_priority_round593_20261114';D=P/'remaining_bench_controls609';D.mkdir(exist_ok=True)

def relocate(template,name,seed,port):
 j=copy.deepcopy(template);old=j['folder'];folder=D/'jobs'/name
 def change(v):
  if isinstance(v,str):return v.replace(old,str(folder))
  if isinstance(v,list):return [change(x) for x in v]
  if isinstance(v,dict):return {k:change(x) for k,x in v.items()}
  return v
 j=change(j);j.update(id=name,seed=seed,port=port,folder=str(folder),prior_sources=[],reused={},attempt_limit=3,concurrency=12,live_trial_limit=12,per_backend_live_trial_limit=12,environment_preparation_limit=8)
 folder.mkdir(parents=True,exist_ok=True)
 return j

def main():
 jobs=[];port=9400
 auto=json.loads((P/'jobs/auto_fcd_s333/job.json').read_text());tb=json.loads((P/'jobs/tb_claw_transfer_fcd_s222/job.json').read_text())
 for seed in [222,333,444]:
  for arm in ['base','no_error','no_loop','constant_intensity','temperature_only','presence_only']:
   name=f'auto_{arm}_s{seed}_round609';j=relocate(auto,name,seed,port);port+=1
   if arm=='base':j['policy']='fixed_base';j.pop('automation468',None)
   else:
    j['automation_ablation609']=arm
    cfg=j['automation468']
    if arm=='no_error':cfg['errors']=False
    elif arm=='no_loop':cfg['loops']=False;cfg['search_streak']=0
    elif arm=='constant_intensity':cfg['adaptive']=False
    elif arm=='temperature_only':cfg['presence_channel']=False
    elif arm=='presence_only':cfg['temperature']=False
   j.update(evidence_arm593=arm,priority=0 if arm=='base' else 1)
   spec=Path(j['folder'])/'job.json';spec.write_text(json.dumps(j,indent=2))
   jobs.append(dict(id=name,seed=seed,benchmark='automationbench',folder=j['folder'],spec=str(spec),planned=600,priority=j['priority'],arm=arm))
 for seed in [0,111,333]:
  for arm in ['fcd','base','no_loop','no_error_trigger','no_adaptive','temperature_only','presence_only']:
   name=f'tb_{arm}_s{seed}_round609';j=relocate(tb,name,seed,port);port+=1
   for key in ['unstarted_attempt_offsets','routing_ablation579','components404']:j.pop(key,None)
   j['policy']='typed_adaptive_stall' if arm=='fcd' else 'fixed_base' if arm=='base' else f'ablate_tb_{arm}404'
   j['agent_import_path']='power_agent.tb21_registered_sampling_round335:RegisteredTerminalAgent' if arm=='base' else 'power_agent.tb21_transfer_entry_round601:ProgressSamplingAgent'
   j.update(evidence_arm593=arm,priority=0 if arm in ('base','fcd') else 2,host_thread_admission_limit=10000,tb_python='/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python',endpoint_caps538={j['endpoint']:12})
   spec=Path(j['folder'])/'job.json';spec.write_text(json.dumps(j,indent=2))
   jobs.append(dict(id=name,seed=seed,benchmark='terminalbench',folder=j['folder'],spec=str(spec),planned=len(j['tasks']),priority=j['priority'],arm=arm))
 (D/'registration.json').write_text(json.dumps(dict(at=time.time(),jobs=jobs,protocol='Full rosters. Automation uses the existing FCD seeds222/333/444; TB uses0/111/333 and the original typed_adaptive_stall recipe, separately from the Claw-to-TB transfer. Keep all completed historical results; no score-based seed replacement.'),indent=2))
 if not (D/'pool').exists():(D/'pool').symlink_to(P/'pool',target_is_directory=True)
 py=R/'artifacts/clawarena_team_env_round305/bin/python';env={k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')};env.update(PYTHONPATH=str(R),AGENTBAY_LOG_LEVEL='CRITICAL')
 code='from pathlib import Path; import scripts.queue_evidence_round593 as q; q.D=Path('+repr(str(D))+'); q.main()'
 with (D/'queue.log').open('ab') as out:
  child=subprocess.Popen([str(py),str(R/'scripts/process_supervisor_round457.py'),'--state',str(D/'queue_supervisor.json'),'--',str(py),'-c',code],cwd=R,env=env,stdout=out,stderr=out,stdin=subprocess.DEVNULL,start_new_session=True)
 print(json.dumps(dict(jobs=len(jobs),automation_task_runs=sum(j['planned'] for j in jobs if j['benchmark']=='automationbench'),tb_task_runs=sum(j['planned'] for j in jobs if j['benchmark']=='terminalbench'),queue_pid=child.pid)))
if __name__=='__main__':main()
