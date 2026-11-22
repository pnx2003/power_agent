"""Reuse the first valid outcome of a separately dispatched, identical TB task."""
import json
from pathlib import Path
import time
REGISTRY=Path('/cpfs01/pnx/power_agent/artifacts/qwen35_evidence_priority_round593_20261114/tb_capacity606/delegations.json')
def read(path):
 try:return json.loads(Path(path).read_text())
 except (OSError,ValueError):return {}
def adopt(manifest_path,name,registry=REGISTRY):
 manifest_path=Path(manifest_path)
 assignments=read(registry).get('manifests',{}).get(str(manifest_path.resolve()),{})
 if not assignments:return False
 row=next(r for r in read(manifest_path)['rows'] if r['name']==name)
 item=assignments.get(row['task'])
 if not item:return False
 from scripts.run_terminal_research_round335 import valid_outcome
 folder=Path(item['folder'])
 while True:
  source_manifest=read(folder/'terminal_manifest.json')
  for selected in source_manifest.get('rows',[]):
   if selected['task']!=row['task']:continue
   outcome=Path(selected['outcome'])
   if valid_outcome(outcome) is None:continue
   destination=Path(row['outcome']).parent
   if destination.exists():return False
   destination.parent.mkdir(parents=True,exist_ok=True)
   destination.symlink_to(outcome.parent.resolve(),target_is_directory=True)
   notes=manifest_path.parent/'delegated_trials606';notes.mkdir(exist_ok=True)
   (notes/(row['task']+'.json')).write_text(json.dumps(dict(task=row['task'],
       source_outcome=str(outcome),original_trial=name,first_valid=True,
       sampling_and_task_configuration_unchanged=True),indent=2))
   return True
  state=read(folder/'supervisor.json');pid=state.get('supervisor_pid')
  if pid:
   from scripts.shared_endpoint_actor_reservations import process_live
   if not process_live(pid):return False
  elif time.time()-item['registered_at']>120:return False
  time.sleep(2)
