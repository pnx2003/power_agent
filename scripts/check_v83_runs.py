"""Report partial long-reply refill and SkillsBench method-only progress."""
import json
from pathlib import Path
from datetime import datetime,timezone
from scripts.analyze_v68_results import result_metadata
from scripts.run_tb21_v79_sampling import ROOT,alive
from scripts.run_v83_skillsbench import agent_slots
from scripts.watch_skills_mapped_official_scores import observe as observe_mapped_tests

def latest_results(cells):
 latest={};attempts=[]
 for c in cells:
  jobs=[c['job']]+[a['job'] for key in ('previous_infrastructure_attempts','previous_verifier_integration_attempts') for a in c.get(key,[])]
  for p in (p for job in jobs for p in Path(job).glob('*/result.json')):
   r=result_metadata(p);attempts.append(r)
   if r['task'] not in latest or (r['finished_at'] or '')>(latest[r['task']]['finished_at'] or ''):latest[r['task']]=r
 return latest,attempts

def missing_skills_test_files(result):
 directory=Path(result['result']).parent/'verifier'
 evidence=[]
 for name in ('test-stdout.txt','test-stderr.txt'):
  path=directory/name
  if not path.exists():continue
  for line in path.read_text().splitlines():
   if '/verifier/' in line and ('file or directory not found:' in line or "can't open file" in line and 'No such file or directory' in line):
    evidence.append(dict(path=str(path),line=line))
 return dict(task=result['task'],raw_reward=result['reward'],result=result['result'],
             evidence=evidence) if evidence else None

def report():
 tb=json.loads((ROOT/'artifacts/v83_long_reply_launch_20261011.json').read_text());sb=json.loads((ROOT/'artifacts/v83_skillsbench_launch_20261011.json').read_text())
 old=json.loads((ROOT/'artifacts/v82_full89_results_20261009.json').read_text());prior={r['task']:r for r in old['task_results'] if r['arm']=='memory_mh'}
 now,attempts=latest_results(tb['cells']);assert len(prior)==89;assert set(now)<=set(tb['tasks'])
 merged=dict(prior,**now)
 skills,skill_attempts=latest_results(sb['cells'])
 current_skills,_=latest_results([dict(job=c['job']) for c in sb['cells']])
 scored_skills=[r for r in current_skills.values() if r['exception'] is None and r['reward'] is not None]
 invalid_skills=[audit for r in scored_skills if (audit:=missing_skills_test_files(r))]
 invalid_paths={r['result'] for r in invalid_skills}
 screened_skills=[r for r in scored_skills if r['result'] not in invalid_paths]
 observed_mapped_tests=observe_mapped_tests()
 current_scored_paths={r['result'] for r in scored_skills}
 executed_mapped_tests=[r for r in observed_mapped_tests['completed_mapped_scores']
  if r['result'] in current_scored_paths and r['official_tests_executed']
  and sum((r['test_summary'] or {}).get(k,0) for k in ('passed','failed'))>0]
 error_free_mapped_tests=[r for r in executed_mapped_tests if r['official_score_without_observed_runtime_error']]
 native_rescores=[]
 native_path=ROOT/'artifacts/skills_verifier_path_native_20261011.json'
 if native_path.exists():
  native=json.loads(native_path.read_text())
  task=native['task'];current=current_skills.get(task)
  if native.get('mapping_native_passed') and current and current['result']==native['original_result']:
   native_rescores.append(dict(task=task,original_result=native['original_result'],
    original_raw_reward=current['reward'],
    corrected_reward=native['corrected_verifier_result']['rewards']['reward'],
    actor_rerun=native['actor_rerun'],original_result_modified=native['original_result_modified'],
    official_test_summary=native['test_summary'],evidence=str(native_path)))
 p=Path(sb['source_snapshot'])/'compiled_skillsbench_experience.json'
 out=dict(at=datetime.now(timezone.utc).isoformat(),tb21=dict(selected=32,completed=len(now),passed=sum(r['reward']==1 and r['exception'] is None for r in now.values()),errors=sum(r['exception'] is not None for r in now.values()),merged_passed=sum(r['reward']==1 and r['exception'] is None for r in merged.values()),merged_total=89,all_new_attempts=len(attempts),active_workers=[dict(host=c['host'],pid=c['pid'],trial_slots=c['slots'],agent_slots=agent_slots(c)) for c in tb['cells'] if alive(c.get('pid'))],task_results=list(now.values())),skillsbench=dict(total=87,completed=len(skills),passed=sum(r['reward']==1 and r['exception'] is None for r in skills.values()),errors=sum(r['exception'] is not None for r in skills.values()),compiler_status=sb['compiler_status'],compiled=len(json.loads(p.read_text())['records']) if p.exists() else 0,scheduler_alive=alive(sb.get('scheduler_pid'),b'scripts.run_v83_skillsbench'),active_tasks=[c['task'] for c in sb['cells'] if alive(c.get('pid'))],task_results=list(skills.values())))
 out['skillsbench'].update(completed=len(current_skills),scored=len(scored_skills),
  passed=sum(r['reward']==1 for r in scored_skills),
  errors=sum(r['exception'] is not None for r in current_skills.values()),
  observed_tasks_including_archived_attempts=len(skills),all_attempts=len(skill_attempts),
  archived_infrastructure_failures=sum(len(c.get('previous_infrastructure_attempts',[])) for c in sb['cells']),
  infrastructure_refill_tasks=[c['task'] for c in sb['cells'] if c.get('previous_infrastructure_attempts')],
  archived_verifier_integration_failures=sum(len(c.get('previous_verifier_integration_attempts',[])) for c in sb['cells']),
  verifier_integration_refill_tasks=[c['task'] for c in sb['cells'] if c.get('previous_verifier_integration_attempts')],
  missing_official_test_files=len(invalid_skills),missing_official_test_file_evidence=invalid_skills,
  scores_without_detected_test_path_error=len(screened_skills),
  passes_without_detected_test_path_error=sum(r['reward']==1 for r in screened_skills),
  mapped_scores_with_observed_official_tests=len(executed_mapped_tests),
  mapped_passes_with_observed_official_tests=sum(r['reward'].get('reward')==1 for r in executed_mapped_tests),
  mapped_official_test_execution_evidence=executed_mapped_tests,
  mapped_scores_without_observed_official_runtime_error=len(error_free_mapped_tests),
  mapped_passes_without_observed_official_runtime_error=sum(r['reward'].get('reward')==1 for r in error_free_mapped_tests),
  mapped_reward_sum_without_observed_official_runtime_error=sum(r['reward'].get('reward',0) for r in error_free_mapped_tests),
  mapped_mean_reward_without_observed_official_runtime_error=(sum(r['reward'].get('reward',0) for r in error_free_mapped_tests)/len(error_free_mapped_tests) if error_free_mapped_tests else None),
  mapped_partial_rewards_without_observed_official_runtime_error=[dict(task=r['task'],reward=r['reward'].get('reward'),result=r['result']) for r in error_free_mapped_tests if 0<r['reward'].get('reward',0)<1],
  mapped_official_runtime_exceptions=[r for r in executed_mapped_tests if r['official_runtime_error_evidence']],
  saved_output_native_reverifications=native_rescores,
  saved_output_native_reverified_passes=sum(r['corrected_reward']==1 for r in native_rescores),
  reverification_counting_rule='Independent native official rescoring of saved original output; preserves original raw reward and actor cost, adds no actor attempt, and is reported separately from raw scores.',
  verifier_integrity_note='Raw rewards and scored counts are preserved. Missing /verifier test files mean the official test did not run; those rewards cannot measure actor accuracy. A log without this error is not proof of complete verifier validity.',
  counting_rule='Current refill outcomes determine completed/scored. Both archived pre-agent failures and invalid-test verifier integration attempts remain in all_attempts; their actor costs and raw rewards are preserved in their original results.')
 path=ROOT/'artifacts/v83_progress_20261011.json';path.write_text(json.dumps(out,indent=2)+'\n')
 print(json.dumps({k:({a:b for a,b in v.items() if a!='task_results'} if isinstance(v,dict) else v) for k,v in out.items()}))
if __name__=='__main__':report()
