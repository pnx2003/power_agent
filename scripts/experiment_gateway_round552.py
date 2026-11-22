"""Audited author baselines and matched component removals on explicit endpoints."""
import importlib.util,json,os,sys
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');job=json.loads(Path(os.environ['RESEARCH_JOB_FILE']).read_text())
if job['policy']=='sentinel_author':
 spec=importlib.util.spec_from_file_location('power_agent.sentinel_author_round401',R/'artifacts/sentinel_audit_round459_20261101/source/sentinel_author_round401.py');module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
s=(R/'scripts/experiment_gateway_round509.py').read_text()
if job.get('skills_ablation552'):
 s=s.replace("if JOB.get('consecutive_loop532'):","if JOB.get('skills_ablation552'):\n from power_agent.skills_ablation_round552 import Adapter as ComponentAdapter552\n host.progress_adapter=ComponentAdapter552(host.progress_adapter,JOB['skills_ablation552'])\nif JOB.get('consecutive_loop532'):")
s=s.replace('s=s.replace(needle,patch)','patch=patch.replace(\'original=core.manager\',"if JOB.get(\'evaluation_benchmark\')==\'clawarena_audio\' and JOB[\'policy\']==\'gwa_author\':\\n _manager_deadline552=core.manager\\n async def manager_deadline552(client,body,arm,audit):\\n  from fastapi import HTTPException\\n  try:\\n   async with asyncio.timeout(float(os.environ.get(\'CATEAM_PROVIDER_TIMEOUT_SEC\',\'1200\'))):\\n    return await _manager_deadline552(client,body,arm,audit)\\n  except TimeoutError:\\n   core.emit(\'gateway_errors.jsonl\',dict(audit,error=\'OriginalProviderDeadlineExceeded\',seconds=float(os.environ.get(\'CATEAM_PROVIDER_TIMEOUT_SEC\',\'1200\'))))\\n   raise HTTPException(status_code=504,detail=\'Original provider deadline exceeded\')\\n core.manager=manager_deadline552\\noriginal=core.manager")\ns=s.replace(needle,patch)')
exec(compile(s,str(R/'scripts/experiment_gateway_round509.py'),'exec'))
