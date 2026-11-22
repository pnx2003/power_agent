"""Restart only the selected Qwen/GLM Skills controllers; retain remote attempts."""
from pathlib import Path
import json,os,signal,time,shutil
ROOT=Path(__file__).resolve().parents[1];RUN=ROOT/'artifacts/skills_environment_repair_round408_20261029'
processes={};targets=[]
for p in Path('/proc').glob('[0-9]*'):
 try:
  args=[s.decode(errors='replace') for s in (p/'cmdline').read_bytes().split(b'\0') if s]
  stat=(p/'stat').read_text().rsplit(')',1)[1].split();processes[int(p.name)]=dict(args=args,parent=int(stat[1]))
 except OSError:continue
 if any(a.endswith('/run_skills_resume_round389.py') for a in args):
  folder=Path(args[args.index('--run-dir')+1])/'jobs'/('skillsbench_'+args[args.index('--policy')+1]+'_s111')
  targets.append((int(p.name),folder))
 if any(a.endswith('/queue_glm_benchmarks_round403.py') for a in args) and '--job' in args:
  job=Path(args[args.index('--job')+1])
  if job.parent.name.startswith('skillsbench_'):targets.append((int(p.name),job.parent))
records=[]
for pid,folder in targets:
 for name in ['manifest.json','retry_controller_round315.json','progress.json']:
  p=folder/name;backup=RUN/'restart_before'/folder.relative_to(ROOT)/name
  if p.exists() and not backup.exists():backup.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,backup)
 rows=json.loads((folder/'manifest.json').read_text())['rows']
 descendants={pid}
 while True:
  more={p for p,v in processes.items() if v['parent'] in descendants}
  if more<=descendants:break
  descendants|=more
 selected=[]
 for p in descendants:
  args=processes[p]['args']
  if p==pid or any(a.endswith('/run_skillsbench_retry_round315.py') or 'research_sampling_gateway_round326' in a or a.endswith('/glm_gateway_round403.py') for a in args):selected.append(p)
 for p in selected:
  try:os.kill(p,signal.SIGTERM)
  except ProcessLookupError:pass
 records.append(dict(folder=str(folder.relative_to(ROOT)),controller=pid,stopped_processes=selected,
  valid_before={r['task']:r.get('reward') for r in rows if r.get('valid')},
  active_attempts_retained=[r['task'] for r in rows if r.get('phase')=='running']))
(RUN/'restarted.json').write_text(json.dumps(dict(at=time.time(),jobs=records),ensure_ascii=False,indent=2))
print('Restarted SkillsBench groups:',len(records))
for r in records:print(r['folder'],'preserved valid',len(r['valid_before']),'adopting active',r['active_attempts_retained'])
