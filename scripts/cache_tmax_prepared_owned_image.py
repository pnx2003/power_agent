"""Best-effort nonpausing preparation-only snapshot; probe cleanup is unchanged."""
import asyncio
from datetime import datetime,timezone
import json,os,shlex,time
from pathlib import Path
from agentbay import AgentBay
from dotenv import load_dotenv
from loguru import logger
from harbor.models.task.task import Task
from harbor.models.trial.paths import TrialPaths
from scripts.probe_tmax_training_environment import PublicDockerfileAgentBayEnvironment,TEMPLATE
from scripts.cache_tmax_native_training_images import export_native_image
ROOT=Path('/cpfs01/pnx/power_agent');TASK='task_000000_c19dda5b'
CACHE=ROOT/'artifacts/tmax_native_prepared_failure_cache_c19_helper_snapshot_20261011'
OUTPUT=ROOT/'artifacts/tmax_c19_prepared_helper_snapshot_watch_20261011.json'

def utc():return datetime.now(timezone.utc).isoformat()

async def main():
 load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
 for key in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy']:os.environ.pop(key,None)
 logger.remove();logger.disable('agentbay')
 progress=ROOT/'artifacts/tmax_env_probe_task_000000_c19dda5b_build_compat_retry_20261011/native_build_progress.json'
 meta=json.loads(progress.read_text());task=Task(Path(meta['environment_source']).parent)
 kwargs=json.loads(TEMPLATE.read_text())['environment']['kwargs'].copy();kwargs['score_before_artifact_collection']=False
 paths=TrialPaths(ROOT/'artifacts/tmax_c19_prepared_helper_snapshot_watch_20261011');paths.mkdir()
 env=PublicDockerfileAgentBayEnvironment(environment_dir=task.paths.environment_dir,environment_name='tmax-prepared-export-only',session_id='tmax-prepared-export-only-c19',trial_paths=paths,task_env_config=task.config.environment,**kwargs)
 env._session=(await asyncio.to_thread(AgentBay().get,meta['vm_session'])).session;env._session.link_url='';env._session.token=''
 env._container_name='harbor-tmax-probe-'+TASK+'_build_compat_retry'
 report=dict(pid=os.getpid(),started_at=utc(),phase='waiting_for_owned_native_helpers',vm_session=meta['vm_session'],model_calls=0,cleanup_owned_by_original_probe=True,pauses_original_container=False,task_environment_ready=False)
 def save():OUTPUT.write_text(json.dumps(report,indent=2)+'\n')
 save();deadline=time.monotonic()+1800
 try:
  while time.monotonic()<deadline:
   probe=json.loads((ROOT/'artifacts/tmax_training_environment_probe_build_compat_retry_20261011.json').read_text())['tasks'][TASK]
   if probe['cleanup_complete']:
    report.update(phase='original_cleanup_won_snapshot_race',ended_at=utc());save();return
   result=await env._vm_exec('sudo docker exec '+shlex.quote(env._container_name)+" sh -c 'test -f /tmp/harbor-package-setup.ready && command -v tmux && command -v asciinema && command -v curl'",timeout_sec=30)
   if result.return_code==0:
    report.update(phase='preserving_prepared_helper_filesystem_without_pause',helpers=result.stdout,helpers_ready_observed_at=utc());save()
    image='tmax-public-original:'+TASK
    committed=await env._vm_exec('sudo docker commit --pause=false '+shlex.quote(env._container_name)+' '+shlex.quote(image),timeout_sec=600)
    if committed.return_code:raise RuntimeError('Nonpausing prepared-only commit failed')
    record=await export_native_image(env,image,CACHE)
    record.update(phase='exported_not_task_usable',source='Original task container after standard helper preparation, nonpausing best-effort snapshot; full public base dependencies incomplete',native_task_canary_passed=False,fixtures_present=False,task_environment_ready=False,declared_public_python_dependencies_complete=False,prepared_native_helpers_observed=report['helpers'],original_probe_cleanup_not_delayed=True,original_container_not_paused=True)
    (CACHE/(TASK+'.json')).write_text(json.dumps(record,indent=2)+'\n')
    report.update(phase='prepared_helpers_exported_preparation_only',record=str(CACHE/(TASK+'.json')),ended_at=utc());save();print(json.dumps(report),flush=True);return
   await asyncio.sleep(15)
  report.update(phase='bounded_watch_budget_exhausted',ended_at=utc());save()
 except Exception as error:
  report.update(phase='snapshot_or_export_failed',error=f'{type(error).__name__}: {error}',ended_at=utc());save();print(json.dumps(report),flush=True)
 # No start/stop/delete call: lifecycle and cleanup stay with the original probe.

if __name__=='__main__':asyncio.run(main())
