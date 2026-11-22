"""Read-only native source proof reconciliation; heldout actor gate remains closed."""
import json
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path('/cpfs01/pnx/power_agent')
def main():
 q=json.loads((ROOT/'artifacts/tmax_heldout8_native_preparation_queue_20261011.json').read_text())
 rows=[]
 for c in q['children']:
  p=Path(c['preparation_manifest']);d=json.loads(p.read_text()) if p.exists() else {}
  r=d.get('tasks',{}).get(c['task'],{});cache=ROOT/'artifacts/tmax_native_heldout_image_cache_20261011'/(c['task']+'.json')
  cr=json.loads(cache.read_text()) if cache.exists() else {}
  actual=bool(r.get('passed') and r.get('cleanup_complete') and cr.get('phase')=='ready' and all(cr.get(k) is True for k in ('native_task_canary_passed','fixtures_present','task_environment_ready')) and Path(cr.get('archive','/missing')).is_file() and Path(cr.get('archive','/missing')).stat().st_size==cr.get('archive_bytes'))
  row=dict(task=c['task'],preparation_pid=c.get('pid'),preparation_manifest=str(p),cache_record=str(cache),source_preparation_passed=r.get('passed'),cleanup_complete=r.get('cleanup_complete',False),strict_ready_and_cleaned=actual,archive_bytes=cr.get('archive_bytes'),original_source_scope=cr.get('source',cr.get('source_scope',r.get('build',{}).get('source_scope'))),original_time_limits=r.get('original_time_limits'),declared_resources=r.get('declared_resources'),actual_resources=r.get('actual_resources'),actual_kernel_limits=r.get('cgroup_evidence'),resources_enforced=r.get('resources_enforced'),kernel_limits_match_declared_resources=r.get('kernel_limits_match_declared_resources'),actual_fixture_canary=r.get('fixtures'),actual_module_import_canary=r.get('original_post_install_package_imports'),tmux_working=r.get('tmux_working'),hidden_tests_absent=r.get('hidden_tests_absent'),heldout_actor_evaluation_authorized_by_this_record=False,pytest_import_does_not_prove_official_runner_compatibility=True)
  if c['task']=='task_000005_162ed362':
   row.update(actual_readonly_service_firewall_observation=str(ROOT/'artifacts/tmax_owned_public_runtime_heldout8_162ed362_20261011.json'),user_manager_runtime_supported=False,net_admin_capability_supported=False,source_prepared_does_not_establish_service_or_firewall_task_feasibility=True)
  rows.append(row)
 result=dict(at=datetime.now(timezone.utc).isoformat(),scope='Heldout original source environment preparation only; no actor/label/verifier collection',queue_pid=q['pid'],queue_phase=q['phase'],planned_original_heldout_tasks=q['fixed_original_task_order'],source_ready_cleaned_tasks=sum(r['strict_ready_and_cleaned'] for r in rows),planned_tasks=8,model_calls=0,verifier_calls=0,heldout_labels_used=False,heldout_actor_gate='Closed until a separately frozen fitted head and evaluation protocol',ready_records=rows,cloud_usd_known=False,cost_artifact=str(ROOT/'artifacts/tmax_heldout8_native_preparation_costs_20261011.json'))
 out=ROOT/'artifacts/tmax_heldout8_native_readiness_audit_20261011.json';out.write_text(json.dumps(result,indent=2)+'\n');print(result['source_ready_cleaned_tasks'],str(out))
if __name__=='__main__':main()
