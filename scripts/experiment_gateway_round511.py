"""Explicit model routing for the 39-hour missing-only and sampling campaign."""
import json,os
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');job=json.loads(Path(os.environ['RESEARCH_JOB_FILE']).read_text())
s=(R/'scripts/experiment_gateway_round480.py').read_text()
s=s.replace("if JOB['evaluation_benchmark']=='clawarena_audio':", "if JOB['evaluation_benchmark']=='clawarena_audio':",1)
a=s.index("if JOB['tag']=='qwen35':\n ENDPOINTS=");b=s.index('transport.ready_backends=',a)
s=s[:a]+"ENDPOINTS={str(i):e for i,e in enumerate(JOB['endpoints'])};SLOTS=Path(JOB['slot_directory']);SLOTS.mkdir(exist_ok=True);CAP=12 if JOB['tag']!='glm' else 32\n"+s[b:]
s=s.replace("if not rows:return name,float('inf')","if rows is None:return name,0")
s=s.replace("from power_agent.automationbench_feedback_round468 import Adapter","from power_agent.automation_feedback_round511 import Adapter" if job.get('calibration509') else "from power_agent.automationbench_feedback_round468 import Adapter")
needle='original=core.manager'
patch="""if JOB.get('skills509'):
 from power_agent.skills_feedback_round511 import Adapter as SkillsAdapter
 host.progress_adapter=SkillsAdapter(host.progress_adapter,JOB['skills509'])
host.names={name:i+1 for i,name in enumerate(JOB['seed_tasks'])}
assert core.MODEL==JOB['served_model'], (core.MODEL,JOB['served_model'])
if JOB['tag']=='glm':
 from power_agent.glm_replica_balance_round502 import physical_balanced
 _physical509=physical
 async def physical(client,path,payload,audit):return await physical_balanced(_physical509,client,path,payload,audit,JOB['folder'])
original=core.manager"""
s=s.replace(needle,patch)
s=s.replace("else:\n  from power_agent.clawarena_scenario_round466 import identify_scenario","elif JOB['evaluation_benchmark'] in ('clawarena','clawarena_audio'):\n  from power_agent.clawarena_scenario_round466 import identify_scenario")
s=s.replace("host='127.0.0.1'","host='0.0.0.0'")
s=s.replace('token=transport.backend_context.set(endpoint)',"if JOB['tag']=='qwen36' and JOB['evaluation_benchmark']=='automationbench':client.timeout=httpx.Timeout(float(JOB.get('backend_read_timeout',7200.)),connect=30.)\n token=transport.backend_context.set(endpoint)")
s=s.replace("if __name__=='__main__':", "Path(JOB['folder']).joinpath('gateway509.json').write_text(json.dumps(dict(model=core.MODEL,endpoints=ENDPOINTS,seed=JOB['seed'],policy=JOB['policy'],skills=JOB.get('skills509'),automation=JOB.get('automation468'))))\nif __name__=='__main__':")
exec(compile(s,str(R/'scripts/experiment_gateway_round480.py'),'exec'))
