"""Freeze full-roster, score-independent ablations, without repeating controls."""
import copy,json,time
from pathlib import Path
from power_agent.automationbench_feedback_round468 import CONFIGS
R=Path('/cpfs01/pnx/power_agent');D=R/'artifacts/automation_ablations_round499_20261102';D.mkdir(exist_ok=True)
if (D/'registration.json').exists():raise SystemExit('Already prepared')
base=json.loads((R/'artifacts/automation_anchor_round492_20261102/jobs/qwen_main_wide_anchor_pilot_s111/job.json').read_text());jobs=[]
for mode in ['shared_phase_parameters','untyped_error_recovery']:
 f=D/'jobs'/mode;f.mkdir(parents=True,exist_ok=True);j=copy.deepcopy(base);j.pop('anchor492',None);j.pop('main_local490',None)
 j.update(id='qwen35_automation_'+mode+'_s111',folder=str(f),tasks=list(base['seed_tasks']),automation468=dict(CONFIGS['auto_typed_balanced_p2468'],ablation_mode=mode),ablation499=True,technical_smoke=True,concurrency=2,priority=4,port=40700+len(jobs),prior_sources=[],reused={})
 (f/'job.json').write_text(json.dumps(j,indent=2));jobs.append(dict(id=j['id'],mode=mode,model='qwen35',spec=str(f/'job.json'),folder=str(f),planned=600))
reg=dict(at=time.time(),jobs=jobs,reference='Original auto_typed_balanced_p2468; completed Base and existing ablations reused.',sampling_unit='Reasoning/action phase within a single interactive trajectory',seed=111,budget=dict(max_steps=50,max_reply_tokens=65536,context_tokens=262144),queue_after='All three Qwen3.5 original-method round490 screening pilots finish; existing formal and GLM jobs continue.',order='Sequential groups at concurrency2; retain every first valid result, including zero. First task is technical smoke, independent of reward; then remaining599 run unconditionally.',publication='Only full-roster scores enter the paper; apply the existing at-most-three-missing-as-failure rule. These are ablations, not candidates eligible to replace the main method.')
(D/'registration.json').write_text(json.dumps(reg,indent=2))
s=(R/'scripts/automation_main_gateway_round490.py').read_text().replace("job.get('main_local490')","job.get('ablation499')")
s=s.replace("source=source.replace('core,transport", "source=source.replace('from power_agent.automationbench_feedback_round468 import Adapter','from power_agent.automationbench_ablations_round499 import Adapter')\nsource=source.replace('core,transport")
(R/'scripts/automation_ablation_gateway_round499.py').write_text(s)
s=(R/'scripts/run_automation_main_round490.py').read_text().replace("j.get('main_local490')","j.get('ablation499')").replace('automation_main_gateway_round490','automation_ablation_gateway_round499')
s=s.replace("exec(compile(s,", "s=s.replace(\"job['policy'] in ['sentry_author','gwa_author','sentinel_author'] and not selected\",\"(job.get('technical_smoke') or job['policy'] in ['sentry_author','gwa_author','sentinel_author']) and not selected\")\nexec(compile(s,")
(R/'scripts/run_automation_ablation_round499.py').write_text(s)
print(json.dumps(reg,indent=2))
