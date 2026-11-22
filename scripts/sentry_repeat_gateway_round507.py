"""Fresh serial Sentry replication, with explicit native actor and auxiliary seeds."""
import json,os
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');job=json.loads(Path(os.environ['RESEARCH_JOB_FILE']).read_text());assert job['policy']=='sentry_author' and job.get('repeat507')
s=(R/'scripts/experiment_gateway_round480.py').read_text()
s=s.replace("if not rows:return name,float('inf')","if rows is None:\n      health=await client.get(ENDPOINTS[name]+'/health',timeout=3)\n      health.raise_for_status();rows=[]")
s=s.replace("async def bounded(client,path,payload,audit):","async def bounded(client,path,payload,audit):\n if path=='/v1/chat/completions':payload=dict(payload,seed=audit.get('native_seed',JOB['seed']))")
s=s.replace("async def identified(client,body,arm,audit):","repeat_ordinals={}\nrepeat_indices={name:i+1 for i,name in enumerate(JOB['seed_tasks'])}\nfor journal in [Path(JOB['folder'])/'sampling_stages.jsonl']:\n if journal.exists():\n  for line in journal.open():\n   if not line.endswith('\\n'):continue\n   record=json.loads(line);name=record.get('scenario')\n   repeat_ordinals[name]=max(repeat_ordinals.get(name,0),record.get('repeat_ordinal',0))\nasync def identified(client,body,arm,audit):")
needle="audit=dict(audit,scenario=names[user],evaluation_benchmark='automationbench')"
s=s.replace(needle,needle+"\n  task=audit['scenario'];repeat_ordinals[task]=repeat_ordinals.get(task,0)+1\n  seed=(JOB['seed']*1000003+repeat_indices[task]*10007+1009+repeat_ordinals[task])%2147483647\n  audit=dict(audit,native_seed=seed,repeat_ordinal=repeat_ordinals[task],replicate_seed=JOB['seed'])")
s=s.replace("if __name__=='__main__':","Path(JOB['folder']).joinpath('repeat_gateway507.json').write_text(json.dumps(dict(model=core.MODEL,policy=JOB['policy'],actor=dict(temperature=.7,top_p=1.,top_k=-1,presence=0.),auxiliary_model=core.MODEL,auxiliary_temperature=0.,seed=JOB['seed'],concurrency=JOB['concurrency'],fresh_playbook_path=JOB['sentry_playbook_path'],author_source='third_party/paper_baselines_round400/Sentry',native_seed_explicit=True)))\nif __name__=='__main__':")
exec(compile(s,str(R/'scripts/experiment_gateway_round480.py'),'exec'))
