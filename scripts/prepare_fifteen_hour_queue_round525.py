"""Register a 15-hour campaign, retaining completed trials and fixed task order."""
import copy,json,time,socket
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');A=R/'artifacts';D=A/'fifteen_hour_queue_round525_20261105'
def read(p):return json.loads(Path(p).read_text())
def write(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2)+'\n')
def reuse(folders,dest):
 selected={}
 for folder in folders:
  for p in sorted(folder.glob('attempt*.completed.jsonl')):
   for line in p.read_text().splitlines():
    x=json.loads(line);i=x.get('info')or{};i=json.loads(i) if isinstance(i,str) else i;n=i.get('task_name')
    if n and not x.get('error') and not (x.get('_debug')or{}).get('errors'):selected.setdefault(n,(x,str(p)))
 if selected:
  (dest/'attempt0.completed.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x,p in selected.values()))
 write(dest/'reused_results525.json',{n:p for n,(x,p) in selected.items()})
 return len(selected)
def main():
 D.mkdir(exist_ok=True)
 if (D/'registration.json').exists():print('Already registered');return
 start=time.time();deadline=start+15*3600;jobs=[]
 support=A/'original_anchor_recovery_round518_20261105/jobs'
 cool=A/'exploration_window_round509_20261103/jobs'
 glm=A/'sampling_continuation_round511_20261105/jobs'
 definitions=[
 ('qwen35_support_tail_full',support/'qwen35_automationbench_support_and_tail_pilot_s111', [support/'qwen35_automationbench_support_and_tail_pilot_s111',support/'qwen35_automationbench_support_and_tail_confirmation_s111'],50,65536,True),
 ('qwen35_cool_action04_full',cool/'qwen35_automationbench_cool_action04_pilot_s111',[cool/'qwen35_automationbench_cool_action04_pilot_s111',cool/'qwen35_automationbench_cool_action04_confirmation_s111'],50,65536,False),
 ('glm_action_stall3_full',glm/'glm_automationbench_action_stall3_pilot_s111',[glm/'glm_automationbench_action_stall3_pilot_s111'],50,65536,False),
 ('qwen35_support_tail_steps80_pilot',support/'qwen35_automationbench_support_and_tail_pilot_s111',[],80,65536,True),
 ('qwen35_support_tail_tokens80k_pilot',support/'qwen35_automationbench_support_and_tail_pilot_s111',[],50,80000,True),
 ]
 for name,source,prior,steps,cap,recovery in definitions:
  j=copy.deepcopy(read(source/'job.json'));f=D/'jobs'/name;f.mkdir(parents=True,exist_ok=True)
  j.update(id=name,folder=str(f),tasks=list(j['seed_tasks']) if name.endswith('_full') else list(j['tasks']),concurrency=6,backfill_slots=8,backfill_load_ceiling=10,deadline_epoch=deadline,max_steps=steps,reply_token_cap=cap,dispatch_chunk=12,recovery518=recovery,gateway_script=str(R/'scripts/automation_budget_gateway_round525.py'))
  if j['tag']=='glm':j['concurrency']=8
  j['budget525']=dict(max_steps=steps,reply_token_cap=cap,fee_limit=None,category='matched_original_budget' if (steps,cap)==(50,65536) else 'expanded_budget_diagnostic')
  n=reuse(prior,f);write(f/'job.json',j)
  jobs.append(dict(id=name,tag=j['tag'],benchmark='automationbench',folder=str(f),spec=str(f/'job.json'),planned=len(j['tasks']),reused=n,priority=2 if name.endswith('_full') else 3,runner='run_automation_budget_round525.py',promotion_budget_variant=not name.endswith('_full'),pilot_tasks=list(j['tasks']) if not name.endswith('_full') else None))
 # Qwen3.6: one fixed 24-task calibration; keep the feedback mechanism, cool action decoding.
 source=cool/'qwen36_skillsbench_coupled_recovery_pilot_s111';j=copy.deepcopy(read(source/'job.json'));name='qwen36_skills_action035_pilot_s111';f=D/'jobs'/name;f.mkdir(parents=True,exist_ok=True)
 j.update(id=name,folder=str(f),concurrency=6,environment_preparation_limit=6,deadline_epoch=deadline)
 j['skills509'].update(thought_anchor=.6,action_anchor=.35,delta=.3,presence=.1,window=1,precision=.25,action_cooling=.1)
 write(f/'job.json',j);jobs.insert(0,dict(id=name,tag='qwen36',benchmark='skillsbench',folder=str(f),spec=str(f/'job.json'),planned=len(j['tasks']),priority=1,runner='run_experiment_job_round509.py',start_when_qwen36_existing_at_least=76))
 # Resume each original online Sentry stream in place; retain its own playbook.
 for i in range(2):
  f=A/f'paper_skills_round458_20261101/baseline/jobs/skillsbench_sentry_author_stream{i}'
  jobs.insert(1+i,dict(id=f.name,tag='qwen35',benchmark='skillsbench',folder=str(f),spec=str(f/'job.json'),planned=len(read(f/'job.json')['tasks']),priority=1,runner='run_paper_baselines_round402.py',serial_sentry=True))
 write(D/'registration.json',dict(at=start,deadline_epoch=deadline,hours=15,jobs=jobs,protocol='Skills missing-only first; preserve valid outcomes and serial Sentry playbooks. Three Automation candidates at original 50-turn/65536-token settings go to full600. Two one-axis expanded-budget pilots first fixed48, promoted only above same-task Base and original FCD. No reward-based retry. Model services and existing experiments remain active; stop admitting new chunks after deadline and let in-flight chunks finish.'))
 print(json.dumps(dict(jobs=len(jobs),deadline_epoch=deadline,reused=sum(j.get('reused',0) for j in jobs))))
if __name__=='__main__':main()
