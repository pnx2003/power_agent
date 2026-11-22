"""Locate reusable same-seed official TB/Claw results, independently of reward."""
import json,time
from pathlib import Path
ROOT=Path('/cpfs01/pnx/power_agent');R=ROOT/'artifacts';RUN=R/'experiment_completion_round480_20261101'
def read(p):
 try:return json.loads(p.read_text())
 except FileNotFoundError:return {}
def main():
 paths=[]
 for pattern in ['*/jobs/*/job.json','*/*/jobs/*/job.json','*/*/*/jobs/*/job.json']:
  paths+=list(R.glob(pattern))
 selected=[]
 for p in dict.fromkeys(paths):
  if str(RUN) in str(p):continue
  j=read(p);bench=j.get('benchmark')
  if bench not in ['terminalbench','clawarena']:continue
  model=str(j.get('model') or j.get('served_model') or read(p.parent.parent.parent/'plan.json').get('model') or '')
  text=str(p)+' '+str(j.get('source_snapshot',''))+' '+model
  tag='glm' if 'glm' in text.lower() else 'qwen36' if 'qwen36' in text.lower() or '3.6' in model else 'qwen35'
  tasks=j.get('tasks',[]);scores=read(p.parent/'terminal_scores.json');report=read(p.parent/'report.json')
  rows=report.get('scenarios',[]);values={}
  for t,v in scores.get('scores',{}).items():values[t]=dict(reward=v,outcome=scores.get('selected_outcomes',{}).get(t))
  if bench=='clawarena':
   data=ROOT/'third_party/ClawArena/ClawArena-Team/data/clawarena-team/scenarios'
   for s in rows:
    name=s['scenario_id'];questions=read(data/name/'questions.json')
    if s['rounds_total']==len(questions):values[name]=dict(scenario=s)
  if values:selected.append(dict(folder=str(p.parent),job=j,tag=tag,benchmark=bench,policy=j.get('policy'),seed=j.get('seed'),values=values))
 # The repaired Sentinel Claw run deliberately replaces the old lifecycle adapter.
 p=R/'sentinel_audit_round459_20261101/sentinel_full';j=read(p/'job.json');report=read(p/'report.json')
 if report:selected.append(dict(folder=str(p),job=j,tag='qwen35',benchmark='clawarena',policy='sentinel_author',seed=j['seed'],values={s['scenario_id']:dict(scenario=s) for s in report['scenarios']}))
 # Sentry TB uses only the repaired full streams, never the old failed publication.
 for p in (R/'sentry_tb_repair_round476_20261101').glob('stream*'):
  if not p.is_dir():continue
  j=read(p/'job.json');s=read(p/'terminal_scores.json')
  selected.append(dict(folder=str(p),job=j,tag='qwen35',benchmark='terminalbench',policy='sentry_author',seed=j.get('seed',111),values={t:dict(reward=v,outcome=s.get('selected_outcomes',{}).get(t)) for t,v in s.get('scores',{}).items()},externally_managed=True))
 write=RUN/'existing_outcomes.json';write.write_text(json.dumps(dict(at=time.time(),sources=selected),indent=2));print('Sources with reusable outcomes',len(selected))
 for b in ['terminalbench','clawarena']:
  for tag in ['qwen35','qwen36','glm']:
   rows=[x for x in selected if x['benchmark']==b and x['tag']==tag and x['seed']==111];summary={}
   for x in rows:
    p=x['policy'];summary.setdefault(p,set()).update(x['values'])
   print(b,tag,{k:len(v) for k,v in summary.items() if k.startswith(('main_','ablate_tb_','ablate_claw_')) or k in ['fixed_base','typed_adaptive_stall','ablate_error_types','sentry_author','sentinel_author','gwa_author']})
if __name__=='__main__':main()
