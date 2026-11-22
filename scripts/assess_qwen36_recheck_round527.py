"""Current same-task Automation comparisons and Skills repair provenance."""
import json,time
from pathlib import Path
from scripts.assess_automation_tuning_round493 import outcomes
R=Path('/cpfs01/pnx/power_agent');A=R/'artifacts';D=A/'qwen36_recheck_round527_20261106'
def read(p):return json.loads(p.read_text())
def comparison(candidate,base):
 tasks=sorted(candidate.keys()&base.keys())
 return dict(n=len(tasks),candidate=sum(candidate[t] for t in tasks)/len(tasks),base=sum(base[t] for t in tasks)/len(tasks)) if tasks else dict(n=0)
def scores(folder):return {t:v['score'] for t,v in outcomes(folder).items()}
def main():
 controls={}
 for line in (R/'paper/feedback_conditioned_sampling/data/task_results.jsonl').open():
  x=json.loads(line)
  if x['benchmark']=='AutomationBench':controls.setdefault(x['model'],{}).setdefault(x['method'],{})[x['task']]=x['score']
 reg=read(A/'fifteen_hour_queue_round525_20261105/registration.json');rows=[]
 for j in reg['jobs']:
  if j['benchmark']!='automationbench' or not j['id'].endswith('_full'):continue
  f=Path(j['folder']);v=scores(f);rows.append(dict(id=j['id'],model=j['tag'],completed=len(v),planned=600,comparisons={k:comparison(v,c) for k,c in controls[j['tag']].items() if k in ('Base','FCD','Sentry')}))
 combined={}
 for phase in ('pilot','confirmation','remaining'):combined.update(scores(A/f'exploration_window_round509_20261103/jobs/glm_automationbench_reason09_action04_{phase}_s111'))
 rows.append(dict(id='glm_reason09_action04_full_union',model='glm',completed=len(combined),planned=600,comparisons={k:comparison(combined,c) for k,c in controls['glm'].items() if k in ('Base','FCD')}))
 reg=read(A/'qwen36_completion_round516_20261105/registration.json');base=next(j for j in reg['jobs'] if 'base_full' in j['id']);main=next(j for j in reg['jobs'] if 'main_full' in j['id']);bv=scores(Path(base['folder']));mv=scores(Path(main['folder']))
 rows.append(dict(id=main['id'],model='qwen36',completed=len(mv),base_completed=len(bv),planned=600,comparisons={'Base':comparison(mv,bv)}))
 diag=read(A/'qwen36_skills_diagnostic_round521_20261105/diagnostic.json')
 out=dict(at=time.time(),automation=rows,universal_fixed_configuration_confirmed=False,skills_same_task_diagnostics=diag['paired'],repair_status=read(A/'qwen36_finish_repair_round526_20261106/repair_pipeline/status.json'),findings=['Old Qwen3.6 Skills FCD changes clean sampling from Base temperature0.6/presence0 to temperature1.0/presence0.5; effect remains a hypothesis until rerun','Action035 window1 was ignored and executed profile window2; actual frozen-controller recovery-cycle test now passes','Both Base and FCD have many official wall timeouts; model API errors are uncommon','New VM allocation blocked by malformed shared launch state and max_runtime2880 exceeding API maximum1000; state repaired, atomic unique temporary writes and valid lifecycle applied'],protocol='First valid outcomes retained, zeros retained. Candidate/control comparisons use identical task sets. No cross-candidate per-task score selection. Existing unrelated runs continue.')
 D.mkdir(exist_ok=True);p=D/'assessment.json';p.write_text(json.dumps(out,indent=2));print(json.dumps(dict(artifact=str(p),automation=rows,repair_stage=out['repair_status']['stage']),indent=2))
if __name__=='__main__':main()
