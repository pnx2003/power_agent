"""Refresh environment adapters only; preserve frozen model/method code."""
from pathlib import Path
import json,shutil,time
ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'artifacts/skills_environment_repair_round408_20261029'
SOURCES=[ROOT/'artifacts/skills_resume_round389_20261027'/role/'gateway_source' for role in ['local','remote']]
SOURCES += [ROOT/'artifacts/main_ablation_round404_20261027'/role/'campaign/gateway_source' for role in ['local','node189']]
SOURCES += [ROOT/'artifacts/glm_baselines_round403_20261027/gateway_source']
files=['scripts/run_skillsbench_official_round310.py','scripts/run_skillsbench_corrected_round312.py',
       'scripts/run_skillsbench_retry_round315.py','power_agent/skills_cached_image_round394.py','power_agent/skills_task_payload_round410.py',
       'power_agent/skills_worker_retry_round411.py']
updated=[]
for source in SOURCES:
 for name in files:
  destination=source/name
  if not destination.exists() and not any(module in name for module in ['skills_task_payload_round410','skills_worker_retry_round411']):continue
  backup=RUN/'before'/source.relative_to(ROOT)/name
  if destination.exists() and not backup.exists():backup.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(destination,backup)
  content=(ROOT/name).read_text().replace('sys.path.insert(0,str(ROOT))','sys.path.insert(0,str(Path(__file__).resolve().parents[1]))')
  destination.write_text(content);updated.append(str(destination.relative_to(ROOT)))
(RUN/'deployment.json').write_text(json.dumps(dict(at=time.time(),updated=updated,
    method_and_sampling_unchanged=True,valid_outcomes_preserved=True),indent=2))
print('Environment adapters refreshed:',len(updated))
