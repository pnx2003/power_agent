"""Run only 32 capped memory-MH tasks with 80000-token replies."""
import json,os,shutil,subprocess,sys,time
from pathlib import Path
from datetime import datetime,timezone
from harbor.models.job.config import JobConfig
from scripts.run_tb21_v79_sampling import ROOT,RUNNER,alive
MANIFEST=ROOT/'artifacts/v83_long_reply_launch_20261011.json'
SOURCE=ROOT/'artifacts/v83_long_reply_source_20261011'
def save(m):
 p=MANIFEST.with_suffix('.tmp');p.write_text(json.dumps(m,indent=2)+'\n');p.replace(MANIFEST)
def prepare():
 if MANIFEST.exists():return json.loads(MANIFEST.read_text())
 full=json.loads((ROOT/'artifacts/v82_full89_launch_20261009.json').read_text())
 audit=json.loads((ROOT/'artifacts/v82_historical_gap_audit_20261010.json').read_text())
 tasks=audit['arms']['memory_mh']['stop_tasks']['total_returned_decode_limit'];assert len(tasks)==32
 shutil.copytree(ROOT/'artifacts/v82_error_refill_source_20261010',SOURCE)
 cells=[]
 for host in [145,152]:
  original=next(c for c in full['cells'] if c['host']==host and c['arm']=='memory_mh')
  owned=[t for t in tasks if next(c for c in full['reused_cells']+full['cells'] if c['arm']=='memory_mh' and t in c['tasks'])['host']==host]
  for shard in range(2):
   subset=owned[shard::2];cfg=json.loads(Path(original['config']).read_text());name=f'tb21-v83-memory-mh-long80000-remote{host}-shard{shard}-20261011'
   cfg['job_name']=name;cfg['datasets'][0]['task_names']=subset;cfg['n_concurrent_trials']=2
   a=cfg['agents'][0];a['concurrency_group']=name;k=a['kwargs'];k['llm_kwargs']['max_tokens']=80000;k['total_token_limit']=1000000000
   k['experience_index_path']=str(SOURCE/'compiled_training_experience.json')
   cfg['environment']['import_path']='power_agent.rotating_mirror_environment:RefillAgentBayEnvironment';cfg['environment']['kwargs']['pull_stall_timeout_sec']=1800
   JobConfig.model_validate(cfg);p=ROOT/'artifacts'/f'{name}.json';p.write_text(json.dumps(cfg,indent=2)+'\n')
   cells.append(dict(benchmark='tb21',host=host,seed=original['seed'],tasks=subset,slots=2,config=str(p),job=str(ROOT/'jobs'/name),log=str(ROOT/'logs'/f'{name}.log'),pid=None,status='prepared'))
 m=dict(created_at=datetime.now(timezone.utc).isoformat(),source_snapshot=str(SOURCE),cells=cells,tasks=tasks,total_trials=32,concurrency_per_host=4,method='Frozen v82 memory_mh; per-response 80000; old total-token cap removed (nonbinding accounting ceiling 1e9); agent 7200 sec; MH proposal caps unchanged.',status='prepared',baseline_reused=True)
 save(m);return m
if __name__=='__main__':
 m=prepare()
 for c in m['cells']:
  if c.get('pid') or Path(c['job']).exists():continue
  with Path(c['log']).open('ab') as out:
   p=subprocess.Popen(['bash',str(RUNNER),'--config-plan',c['config'],'--run'],cwd=ROOT,env=dict(os.environ,V78_SOURCE_SNAPSHOT=str(SOURCE)),stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
  c.update(pid=p.pid,status='launched',launched_at=datetime.now(timezone.utc).isoformat());save(m)
 m['status']='launched';save(m)
 print(json.dumps(dict(manifest=str(MANIFEST),total=32,cells=[dict(host=c['host'],pid=c['pid'],tasks=len(c['tasks']),slots=c['slots'],alive=alive(c['pid'])) for c in m['cells']])))
