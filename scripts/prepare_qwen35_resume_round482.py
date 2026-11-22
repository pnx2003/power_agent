import json,shutil
from pathlib import Path
ROOT=Path('/cpfs01/pnx/power_agent');R=ROOT/'artifacts/qwen35_resume_round482_20261102';OLD=ROOT/'artifacts/experiment_completion_round480_20261101';jobs=[]
def register(folder,script,**extra):
 jobs.append(dict(id=folder.name,folder=str(folder),spec=str(folder/'job.json'),script=script,**extra))
for p in sorted((OLD/'jobs').glob('qwen35_automationbench*/job.json')):
 j=json.loads(p.read_text());s=p.parent/'status.json'
 if s.exists() and json.loads(s.read_text()).get('phase')=='finished':continue
 register(p.parent,'run_completion_job_round480.py',kind='automationbench',model='qwen35')
for name in ['glm_automationbench_fixed_base_s111_native','glm_automationbench_auto_typed_balanced_p2468_s111']:
 register(OLD/'jobs'/name,'run_completion_job_round480.py',kind='automationbench',model='glm')
register(OLD/'jobs/qwen35_clawarena_audio_gwa_author_s111','run_completion_job_round480.py',kind='audio',model='qwen35')
endpoints=['http://109.22.128.141:18600','http://109.22.117.207:18600']
for folder in sorted((OLD/'tb_jobs').glob('qwen35*')):
 p=folder/'job.json';j=json.loads(p.read_text());j.update(endpoint=endpoints[0],endpoints=endpoints,embedding_url='http://109.22.117.207:19851/v1',resume_infrastructure_round407=True)
 manifest=folder/'terminal_manifest.json';counts={}
 for row in json.loads(manifest.read_text()).get('rows',[]):counts[row['task']]=counts.get(row['task'],0)+1
 j.update(attempt_limit=3,unstarted_attempt_offsets=counts)
 p.write_text(json.dumps(j,indent=2));register(folder,'run_completion_tb_round480.py',kind='terminalbench',model='qwen35')
for i in range(2):
 folder=ROOT/f'artifacts/sentry_tb_repair_round476_20261101/stream{i}';p=folder/'job.json';j=json.loads(p.read_text());j.update(endpoint=endpoints[i],endpoints=[endpoints[i]]);p.write_text(json.dumps(j,indent=2));register(folder,'run_sentry_repair_round476.py',kind='terminalbench',model='qwen35')
(R/'registration.json').write_text(json.dumps(dict(jobs=jobs,physical_per_host_cap=12,models=['Qwen/Qwen3.5-35B-A3B','glm-5-fp8'],no_qwen36_dispatch=True),indent=2));print([(j['id'],j['kind']) for j in jobs])
