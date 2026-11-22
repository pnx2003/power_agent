"""Dispatch the registered routing ablations across both Qwen hosts and GLM."""
import copy,json,time
from pathlib import Path
from power_agent.automationbench_feedback_round468 import CONFIGS
R=Path('/cpfs01/pnx/power_agent');A=R/'artifacts';D=A/'parallel_ablations_round500_20261102';D.mkdir(exist_ok=True)
if (D/'registration.json').exists():raise SystemExit('Already registered')
old=json.loads((A/'automation_ablations_round499_20261102/registration.json').read_text());jobs=[]
for i,j in enumerate(old['jobs']):
 f=Path(j['folder']);spec=json.loads(Path(j['spec']).read_text());(D/(j['mode']+'_before.json')).write_text(json.dumps(spec,indent=2))
 lane='qwen141' if i==0 else 'qwen_local';spec.update(ablation_backend_names=['141'] if i==0 else ['local'],concurrency=6,dispatch500=True)
 Path(j['spec']).write_text(json.dumps(spec,indent=2));jobs.append(dict(j,lane=lane,tag='qwen35',concurrency=6,runner='run_parallel_ablation_round500.py',supervisor_file='dispatch500_supervisor.json'))
glm=json.loads((A/'automation_anchor_round492_20261102/jobs/glm_main_wide_anchor_pilot_s111/job.json').read_text())
for i,mode in enumerate(['shared_phase_parameters','untyped_error_recovery']):
 f=D/'glm'/mode;f.mkdir(parents=True,exist_ok=True);spec=copy.deepcopy(glm);spec.pop('anchor492',None);spec.pop('main_local490',None)
 spec.update(id='glm_automation_'+mode+'_s111',folder=str(f),tasks=list(spec['seed_tasks']),automation468=dict(CONFIGS['auto_typed_balanced_p2468'],ablation_mode=mode),ablation499=True,dispatch500=True,ablation_backend_names=['glm145'],technical_smoke=True,port=40900+i,concurrency=4,prior_sources=[],reused={})
 (f/'job.json').write_text(json.dumps(spec,indent=2));jobs.append(dict(id=spec['id'],mode=mode,model='glm',tag='glm',lane='glm145',concurrency=4,folder=str(f),spec=str(f/'job.json'),planned=600,runner='run_parallel_ablation_round500.py',supervisor_file='dispatch500_supervisor.json'))
reg=dict(at=time.time(),jobs=jobs,physical_request_caps=dict(qwen_local=12,qwen141=12,glm145=32),actor_concurrency=dict(qwen_local=6,qwen141=6,glm_shared=4,glm_untyped=4),primary_seed=111,reference='Original per-model main controller; no changes to existing formal main or baseline jobs.',policy='Start all four independent jobs together. Preserve first valid Qwen outcomes and all raw logs; finish only missing cases. Same 600 tasks, canonical per-task seeds, 50 steps and 65536 tokens per reply. Technical smoke gates execution validity only, never reward.')
(D/'registration.json').write_text(json.dumps(reg,indent=2))
s=(R/'scripts/automation_ablation_gateway_round499.py').read_text();needle="source=source.replace('core,transport"
s=s.replace(needle,"source=source.replace('transport.ready_backends=lambda:list(ENDPOINTS.values())',\"if JOB.get('ablation_backend_names'):\\n ENDPOINTS={k:v for k,v in ENDPOINTS.items() if k in JOB['ablation_backend_names']}\\n assert ENDPOINTS\\ntransport.ready_backends=lambda:list(ENDPOINTS.values())\")\n"+needle)
s=s.replace("host.names={name:i+1 for i,name in enumerate(JOB['seed_tasks'])}","host.names={name:i+1 for i,name in enumerate(JOB['seed_tasks'])}\\nhost.ordinals.clear()")
s=s.replace('budget_unchanged=True)',"budget_unchanged=True,endpoints=ENDPOINTS)")
(R/'scripts/parallel_ablation_gateway_round500.py').write_text(s)
s=(R/'scripts/run_automation_ablation_round499.py').read_text().replace('automation_ablation_gateway_round499','parallel_ablation_gateway_round500')
(R/'scripts/run_parallel_ablation_round500.py').write_text(s)
print(json.dumps(reg,indent=2))
