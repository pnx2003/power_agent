"""Register the authorized 15-hour supplementary experiment window."""
import collections,copy,json,time
from datetime import datetime,timezone,timedelta
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');A=R/'artifacts';D=A/'experiment_window_round501_20261102';D.mkdir(exist_ok=True)
if (D/'registration.json').exists():raise SystemExit('Already registered')
started=time.time();deadline=started+15*3600;jobs=[];targets=[]
def target(path,role):targets.append(dict(state=str(path),role=role))
for run,role in [('parallel_ablations_round500_20261102','new_qwen_glm_routing_ablations'),('automation_main_local_round490_20261102','original_method_local_tuning'),('automation_anchor_round492_20261102','nominal_sampling_calibration')]:target(A/run/'queue_supervisor.json',role)
target(A/'automation_assessment_round493_20261102/continuation_supervisor.json','tuning_confirmation_and_full_continuations')
for name,run,runner in [('glm_main_stronger_pilot_s111','automation_main_local_round490_20261102','run_automation_main_round490.py'),('glm_main_longer_pilot_s111','automation_main_local_round490_20261102','run_automation_main_round490.py'),('glm_main_wide_anchor_pilot_s111','automation_anchor_round492_20261102','run_automation_anchor_round492.py')]:
 f=A/run/'jobs'/name;jobs.append(dict(id=name,kind='automation_tuning',folder=str(f),spec=str(f/'job.json'),runner=runner,concurrency=json.loads((f/'job.json').read_text())['concurrency']))
# Missing-only TB baseline continuations retain the original source and policy.
roster=json.loads((A/'main_ablation_round404_20261027/local/campaign/plan.json').read_text())['tasks']['terminalbench']
for name in ['qwen35_sentinel_author','qwen35_gwa_author']:
 f=A/'experiment_completion_round480_20261101/tb_jobs'/name;p=f/'job.json';j=json.loads(p.read_text());(D/(name+'_before.json')).write_text(json.dumps(j,indent=2))
 if name=='qwen35_sentinel_author':
  old=A/'paper_skills_round458_20261101/baseline/jobs/terminalbench_sentinel_author/terminal_scores.json';prior=json.loads(old.read_text()).get('scores',{}) if old.exists() else {};j['tasks']=[t for t in roster if t not in prior]
 j.update(cache_transport_round448=True,concurrency=2,environment_preparation_limit=2,live_trial_limit=2,per_backend_live_trial_limit=2,resume_infrastructure_round407=True)
 p.write_text(json.dumps(j,indent=2));jobs.append(dict(id=name,kind='tb_baseline_missing',folder=str(f),spec=str(p),runner='run_completion_tb_round480.py',concurrency=2))
for name in ['qwen35_ablate_tb_no_loop404','qwen35_ablate_tb_no_error_trigger404','qwen35_ablate_tb_no_adaptive404','qwen35_ablate_tb_presence_only404']:target(A/'experiment_completion_round480_20261101/tb_jobs'/name/'resume494_supervisor.json','running_tb_ablation_missing_only')
# Skills pilots are already running; do not duplicate or restart them.
for j in json.loads((A/'qwen35_resume_round482_20261102/skills_registration.json').read_text())['jobs']:target(Path(j['folder'])/'resume482_supervisor.json','running_skills_pilot')
for j in jobs:j['supervisor_state']=str(Path(j['folder'])/'window501_supervisor.json')
target(D/'queue_supervisor.json','window_additional_jobs')
reg=dict(start_epoch=started,deadline_epoch=deadline,duration_hours=15,start_utc=datetime.fromtimestamp(started,timezone.utc).isoformat(),deadline_utc=datetime.fromtimestamp(deadline,timezone.utc).isoformat(),deadline_beijing=datetime.fromtimestamp(deadline,timezone(timedelta(hours=8))).isoformat(),jobs=jobs,deadline_targets=targets,protected=['Original AutomationBench Base/main/Sentry/GWA evaluations','Original TB Sentry streams','Existing ClawArena GWA/audio run','All model, Gemma and embedding services'],unavailable=['Qwen3.6 has no live model endpoint; no Qwen3.6 task is routed to Qwen3.5'],rules='Retain first valid outcomes including zeros; fill only missing cases. No repeat of completed or user-zero-scored controls. Existing hardware request caps stay12/12/32. Stop only named supplementary queue supervisors at deadline and preserve their logs. Existing formal evaluations and model services remain running.')
(D/'registration.json').write_text(json.dumps(reg,indent=2));print(json.dumps({k:v for k,v in reg.items() if k not in ['deadline_targets']},indent=2))
