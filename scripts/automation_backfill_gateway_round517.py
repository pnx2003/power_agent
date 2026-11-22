"""Use spare Qwen physical slots while reserving capacity for matched SkillsBench."""
import json,os
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');job=json.loads(Path(os.environ['RESEARCH_JOB_FILE']).read_text())
outer=(R/'scripts/experiment_gateway_round509.py').read_text()
if job.get('feedback511'):outer=outer.replace('power_agent.automation_qwen_params_round506','power_agent.automation_feedback_round511')
extra='''
s=s.replace('while selected is None:\\n  for h in hosts:', 'while selected is None:\\n  hosts=await ordered_hosts(client,audit)\\n  for h in hosts:')
s=s.replace('for i in range(CAP):', "for i in range(min(CAP,int(JOB.get('backfill_slots',CAP)))):")
s=s.replace("for h in hosts:\\n   if time.time()", "for h in hosts:\\n   if JOB['tag']=='qwen35' and _load_cache.get('loads',{}).get(h,0)>=JOB.get('backfill_load_ceiling',10):continue\\n   if time.time()")
'''
outer=outer.replace('exec(compile(s,',extra+'\nexec(compile(s,')
exec(compile(outer,str(R/'scripts/experiment_gateway_round509.py'),'exec'))
