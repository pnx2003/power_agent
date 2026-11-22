"""Apply the user's existing <=3 missing-task rule to mature full81 reports."""
import json,time
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');A=R/'artifacts';D=A/'qwen36_finish_repair_round526_20261106'
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def main():
 reports={}
 for model in ('qwen35','glm','qwen36'):
  tasks=[];scores={}
  for phase in ('pilot','confirmation','remaining'):
   f=A/f'exploration_window_round509_20261103/jobs/{model}_skillsbench_coupled_recovery_{phase}_s111';tasks+=read(f/'job.json')['tasks']
   scores.update({r['task']:r['reward'] for r in read(f/'manifest.json').get('rows',[]) if r.get('valid') and r.get('reward') is not None})
  missing=set(tasks)-scores.keys();complete=len(tasks)==81 and len(missing)<=3
  final={task:scores.get(task,0.) for task in tasks} if complete else scores
  reports[model]=dict(planned=81,statistical_complete=complete,raw_valid=len(scores),mean=sum(final.values())/len(final),scores=final,uncollected=sorted(missing),policy='User-authorized final missing <=3 tasks counted incorrect; original attempt manifests retained unchanged.')
 scores={};tasks=[]
 for i in range(2):
  f=A/f'paper_skills_round458_20261101/baseline/jobs/skillsbench_sentry_author_stream{i}';tasks+=read(f/'job.json')['tasks'];scores.update({r['task']:r['reward'] for r in read(f/'manifest.json').get('rows',[]) if r.get('valid') and r.get('reward') is not None})
 missing=set(tasks)-scores.keys();complete=len(missing)<=3;final={t:scores.get(t,0.) for t in tasks} if complete else scores
 reports['qwen35_sentry']=dict(planned=81,statistical_complete=complete,raw_valid=len(scores),mean=sum(final.values())/len(final),scores=final,uncollected=sorted(missing),policy='Same user-authorized <=3 rule; separate serial stream playbooks retained.')
 (D/'formal_skills_results.json').write_text(json.dumps(dict(at=time.time(),reports=reports),indent=2)+'\n')
 print(json.dumps({k:{x:v[x] for x in ('statistical_complete','raw_valid','mean')} for k,v in reports.items()}))
if __name__=='__main__':main()
