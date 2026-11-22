"""Register only unmet comparisons under the user's model-specific criteria."""
import copy,json,time
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');A=R/'artifacts';D=A/'acceptance_policy_round532_20261106';B=A/'exploration_window_round509_20261103/jobs'
def read(p):return json.loads(p.read_text())
def write(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2))
def main():
 if (D/'registration.json').exists():return
 jobs=[]
 def add(j,name,runner,role):
  f=D/'jobs'/name;j=copy.deepcopy(j);j.update(id=name,folder=str(f));j.pop('deadline_epoch',None);write(f/'job.json',j);jobs.append(dict(id=name,folder=str(f),spec=str(f/'job.json'),job=j,runner=runner,role=role))
 t=read(A/'qwen36_finish_repair_round526_20261106/repair_pipeline/jobs/mild_feedback_pilot/job.json')
 for name,onecall in [('consecutive_phase_recovery',False),('consecutive_single_call_recovery',True)]:
  j=copy.deepcopy(t);j.update(concurrency=2,environment_preparation_limit=2,consecutive_loop532=2);j['skills509']['single_call_recovery532']=onecall
  add(j,'qwen36_skills_'+name,'run_experiment_job_round509.py','q36_skills_pilot')
 t=read(B/'qwen35_automationbench_cool_action04_pilot_s111/job.json')
 for name,thought,action in [('native_support',.7,.7),('base_support',.6,.6),('native_split_support',.8,.6)]:
  j=copy.deepcopy(t);j.update(endpoints=['http://109.22.128.141:18600'],endpoint='http://109.22.128.141:18600',concurrency=3,backfill_slots=12,backfill_load_ceiling=12,dispatch_chunk=128,reply_token_cap=65536)
  j['automation468'].update(thought_anchor=thought,action_anchor=action,thought_presence_anchor=0.,support532_top_p=1.,support532_top_k=-1)
  add(j,'qwen35_auto_'+name,'run_automation_budget_round525.py','q35_auto_pilot')
 t=read(A/'experiment_completion_round480_20261101/jobs/qwen35_clawarena_audio_main_claw404_s111/job.json');route=read(B/'qwen35_skillsbench_coupled_recovery_pilot_s111/job.json')
 for minimum in [2,3]:
  j=copy.deepcopy(t);j.update(tasks=list(j['all_audio_tasks']),seed_tasks=list(j['all_audio_tasks']),reused={},prior_sources=[],served_model=route['served_model'],endpoints=['http://109.22.128.141:18600'],endpoint='http://109.22.128.141:18600',slot_directory=route['slot_directory'],concurrency=1,consecutive_loop532=minimum)
  add(j,'qwen35_claw_audio_consecutive'+str(minimum),'run_experiment_job_round509.py','q35_audio_full')
 for i in range(2):
  f=A/f'sentry_tb_repair_round476_20261101/stream{i}';j=read(f/'job.json');j.update(endpoints=['http://109.22.128.141:18600'],endpoint='http://109.22.128.141:18600',tag='qwen35',folder=str(f),cache_transport_round448=True,concurrency=1);write(f/'job.json',j)
  jobs.append(dict(id=j['id'],folder=str(f),spec=str(f/'job.json'),job=j,runner='run_completion_tb_round480.py',role='q35_tb_sentry_missing'))
 write(D/'registration.json',dict(at=time.time(),jobs=jobs,criteria={'qwen35':'Strictly greater than Base, Sentry, and all registered formal ablations on the same complete task set','glm':'Strictly greater than Base','qwen36':'Strictly greater than Base'},protocol='Stop already-qualified repeats. No new GLM repeats. Preserve all completed valid results. Qwen3.6 Skills two fixed24 candidates test consecutive-loop repair and single-call recovery separately; only above same-task Base proceeds to full81. Qwen3.5 Automation fixed48 support-calibration pilots, independent48 then remaining504 only after exceeding same-task controls. Qwen3.5 audio fixed21 per candidate, retain original non-audio results. TB Sentry missing-only on original streams and original playbooks. Original tool prompts, official budgets, and valid-zero policy retained.'))
 print(json.dumps({'jobs':len(jobs),'folder':str(D)}))
if __name__=='__main__':main()
