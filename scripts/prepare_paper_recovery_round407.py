"""Register repaired baseline adapters and disjoint calibration top-ups."""
import copy,json,os,signal,shutil,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'artifacts/paper_baselines_round402_20261027'

def write(p,d):p.parent.mkdir(exist_ok=True,parents=True);p.write_text(json.dumps(d,indent=2))
def main():
 import sys
 sys.path.insert(0,str(ROOT))
 from scripts.build_calibration_tasks_round401 import build,DEST
 build(count=300)
 p=RUN/'plan.json';plan=json.loads(p.read_text())
 for job in plan['jobs']:
  if job['endpoint'].startswith('http://109.22.128.160:'):job['endpoint']='http://109.22.128.168:18600'
  job['resume_infrastructure_round407']=True
  if job['policy']=='gwa_author':job.update(superseded_round407=True,counted_in_nine_evaluations=False)
  write(RUN/'jobs'/job['id']/'job.json',job)
 if not any(j.get('adapter_revision')=='407' for j in plan['jobs']):
  for old in list(plan['jobs']):
   if old['policy']!='gwa_author':continue
   new=dict(old,id=old['id'].replace('_s111','_v407_s111'),adapter_revision='407',
       port=old['port']+300,counted_in_nine_evaluations=True,concurrency=4)
   new.pop('superseded_round407',None)
   new['sentry_playbook_path']=str(RUN/'jobs'/new['id']/'unused_playbook.json')
   write(RUN/'jobs'/new['id']/'job.json',new);plan['jobs'].append(new)
  for bench in ['skillsbench','clawarena']:
   old=next(j for j in plan['jobs'] if j['policy']=='calibration_actor' and j['benchmark']==bench)
   new=dict(old,id=bench+'_calibration_actor_v407_s111',adapter_revision='407',
       concurrency=8,port=old['port']+310,counted_in_nine_evaluations=False)
   if bench=='skillsbench':new['tasks']=[f'calibration401-{i:03d}' for i in range(300)]
   else:new['tasks']=[f's_calibration401_{i:03d}' for i in range(150,300)]
   write(RUN/'jobs'/new['id']/'job.json',new);plan['jobs'].insert(3,new)
 plan.update(remote_inference_hosts=['109.22.128.147','109.22.128.168'],recovery_round407=dict(
     at=time.time(),baseline_groups=9,source_bugs_repaired=['GWA tokenizer BatchEncoding serialization',
     'GWA final action schema binding','calibration task index registration','Claw metrics nesting',
     'Skills calibration workspace write permissions'],old_gwa_scores='diagnostic only; separate corrected runs'))
 write(p,plan)
 # Existing snapshots are intentionally updated only for the repaired adapters.
 for kind in ['terminal_source','calibration_terminal_source']:
  source=RUN/kind
  for name in ['gwa_author_round401.py','tb21_gwa_author_round401.py','public_trace_round401.py']:
   shutil.copyfile(ROOT/'power_agent'/name,source/'power_agent'/name)
 source=RUN/'calibration_terminal_source';templates=json.loads((source/'templates.json').read_text());base=copy.deepcopy(next(iter(templates.values())))
 memory=source/'compiled_training_experience.json';data=json.loads(memory.read_text());records={r['instruction']:r for r in data['records']}
 for task in sorted((DEST/'terminalbench').iterdir()):
  value=copy.deepcopy(base);value['task']['path']=str(task)
  value['agent']['kwargs']['experience_index_path']=str(memory)
  templates[task.name]=value
  instruction=(task/'instruction.md').read_text()
  records[instruction]=dict(task=task.name,instruction=instruction,guide='',references=[],
      grounded_lessons=[],transfer_confidence=0.,extraction_schema='calibration-empty-public-context')
  public=source/'task_public_inputs'/task.name;public.mkdir(exist_ok=True,parents=True)
  for name in ['instruction.md','task.toml']:shutil.copyfile(task/name,public/name)
 data['records']=list(records.values());write(memory,data);write(source/'templates.json',templates)
 # Keep completed old calibration fixtures untouched; append new Claw fixtures
 # via a separate inventory owned by the new job.
 clawjob=next(j for j in plan['jobs'] if j['id']=='clawarena_calibration_actor_v407_s111')
 inventory=RUN/'jobs'/clawjob['id']/'inventory.json'
 write(inventory,[dict(scenario_id=t,status='queued') for t in clawjob['tasks']])
 # Retire only superseded GWA coordinators and their failed transports.
 state=json.loads((RUN/'queue_status.json').read_text())
 roots=[pid for name,pid in state.get('active',{}).items() if '_gwa_author_' in name]
 children={}
 for proc in Path('/proc').glob('[0-9]*/stat'):
  try:
   vals=proc.read_text().rsplit(')',1)[1].split();children.setdefault(int(vals[1]),[]).append(int(proc.parent.name))
  except (OSError,ValueError):pass
 targets=set(roots);todo=list(roots)
 while todo:
  for pid in children.get(todo.pop(),[]):
   if pid not in targets:targets.add(pid);todo.append(pid)
 for pid in targets:
  try:
   argv=Path(f'/proc/{pid}/cmdline').read_bytes()
   if b'chisel' in argv or b'skillsbench_relay_worker' in argv:continue
   os.kill(pid,signal.SIGTERM)
  except (FileNotFoundError,ProcessLookupError):pass
 # Restart just the queue master. Other live baseline coordinators are adopted.
 try:os.kill(900028,signal.SIGTERM)
 except ProcessLookupError:pass
 time.sleep(2)
 log=(RUN/'queue_recovery_round407.log').open('a')
 child=subprocess.Popen(['/tmp/power-agent-paper-env401/bin/python','-u',str(ROOT/'scripts/queue_paper_baselines_round402.py'),'--run'],cwd=ROOT,stdout=log,stderr=log,stdin=subprocess.DEVNULL,start_new_session=True)
 write(ROOT/'artifacts/urgent_completion_round407_20261029/paper_launch.json',dict(pid=child.pid,at=time.time(),baseline_groups=9))
 print('PAPER_QUEUE',child.pid,'registered',len(plan['jobs']),flush=True)
if __name__=='__main__':main()
