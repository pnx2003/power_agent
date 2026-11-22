"""Register missing primary evaluations and matched final Skills component controls."""
import copy,json,socket,time
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');A=R/'artifacts';D=A/'qwen35_paper_completion_round552_20261108';ENDPOINT='http://109.22.117.207:18620'
def read(p):return json.loads(p.read_text())
def write(p,x):p.parent.mkdir(exist_ok=True,parents=True);p.write_text(json.dumps(x,indent=2))
def main():
 if (D/'registration.json').exists():return
 jobs=[];canonical=read(A/'main_method_research_round445_20261031/registration.json')['skills']['canonical_tasks'];template=read(A/'exploration_window_round509_20261103/jobs/qwen35_skillsbench_coupled_recovery_pilot_s111/job.json')
 def add(j,f,runner,kind,priority,slots=1,dependency=None):
  j=copy.deepcopy(j);f.mkdir(exist_ok=True,parents=True);j.update(folder=str(f),endpoint=ENDPOINT,endpoints=[ENDPOINT],tag='qwen35',served_model='Qwen/Qwen3.5-35B-A3B',source=str(R),gateway_script=str(R/'scripts/experiment_gateway_round552.py'),concurrency=slots,environment_preparation_limit=slots,environment_image='imgc-0ab5tdsjesr71dh6e',slot_directory=str(D/'request_slots'),endpoint_caps538={ENDPOINT:6},backend_read_timeout=7200.,shared_assets=template['shared_assets'],skills_template_path=template['skills_template_path'],seed_tasks=canonical if kind=='skills' else j.get('all_audio_tasks',j['tasks']),embedding_url='http://127.0.0.1:19851/v1',wait_for_skills_round480=False)
  if kind=='skills':j['evaluation_benchmark']='skillsbench'
  with socket.socket() as s:s.bind(('127.0.0.1',0));j['port']=s.getsockname()[1]
  for k in ['deadline_epoch']:j.pop(k,None)
  write(f/'job.json',j);jobs.append(dict(id=f.name,folder=str(f),spec=str(f/'job.json'),runner=runner,kind=kind,priority=priority,slots=slots,dependency=dependency,planned=len(j['tasks'])))
 for policy in ['sentinel_author','gwa_author']:
  f=A/f'paper_skills_round458_20261101/baseline/jobs/skillsbench_{policy}';j=read(f/'job.json');j.pop('progress_profile',None);j.pop('skills509',None);add(j,f,'run_experiment_job_round509.py','skills',0,dependency='embedding' if policy=='gwa_author' else None)
 f=A/'paper_skills_round458_20261101/baseline/jobs/terminalbench_sentinel_author';j=read(f/'job.json');add(j,f,'run_completion_tb_round480.py','tb',0,slots=2)
 f=A/'experiment_completion_round480_20261101/jobs/qwen35_clawarena_audio_gwa_author_s111';j=read(f/'job.json');j.update(omni_api_base552='http://109.22.117.207:18912/v1');add(j,f,'run_audio_completion_round552.py','audio',0,dependency='gemma_embedding')
 j=read(A/'experiment_completion_round480_20261101/jobs/qwen35_clawarena_audio_fixed_base_s111/job.json');j.update(id='qwen35_clawarena_audio_fixed_explore_s111',policy='fixed_explore',tasks=list(j['all_audio_tasks']),reused={},prior_sources=[],omni_api_base552='http://109.22.117.207:18912/v1');j.pop('progress_profile',None);f=A/'experiment_completion_round480_20261101/jobs/qwen35_clawarena_audio_fixed_explore_s111';add(j,f,'run_audio_completion_round552.py','audio',0,dependency='gemma')
 for mode in ['no_error_trigger','no_loop','no_adaptive','temperature_only','presence_only','shared_phase_parameters','untyped_error_recovery']:
  j=copy.deepcopy(template);j.update(id='qwen35_skills_coupled_'+mode+'_s111',tasks=list(canonical),skills_ablation552=mode);j['progress_profile']['errors']=mode!='no_error_trigger';j['progress_profile']['loops']=mode!='no_loop';f=D/'skills_ablations'/mode;add(j,f,'run_experiment_job_round509.py','skills',1,slots=2)
 write(D/'registration.json',dict(at=time.time(),jobs=jobs,endpoint=ENDPOINT,slots=6,seed=111,scope='Qwen3.5 paper completion only; reuse first valid results including zero. GLM andQwen3.6 remain paused. Base/Sentry/GWA costs reconstructed without new evaluation. No extra seeds or new benchmarks.',refresh='Refresh paper on new valid outcomes; formal groups missing<=5 use zero on full roster. Matched coupled ablation controls replace reference controls together after completion.'))
 (D/'request_slots').mkdir(exist_ok=True);print('registered',len(jobs),'jobs')
if __name__=='__main__':main()
