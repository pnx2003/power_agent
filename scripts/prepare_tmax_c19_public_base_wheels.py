"""Prepare the original c19 normal-PyPI base command, without replaying git setup."""
from datetime import datetime,timezone
import json,os,shlex,shutil,subprocess
from pathlib import Path
from agentbay import AgentBay
from dotenv import load_dotenv
from loguru import logger
from packaging.utils import canonicalize_name
from scripts.prepare_tmax_public_setup_wheels import TARGET_PROGRAM, PROXY_NAMES
from scripts.repair_tmax_native_wheel_closure import audit,PIP_PATH
ROOT=Path('/cpfs01/pnx/power_agent');TASK='task_000000_c19dda5b'
OUTPUT=ROOT/'artifacts/tmax_public_base_wheel_cache_20261011'/TASK
SOURCE=ROOT/'data/tmax_executable_training_tasks_20261011'/TASK/'environment/base_install.sh'
CACHE=ROOT/'artifacts/tmax_native_training_image_cache_20261011'
SEED=ROOT/'artifacts/tmax_public_setup_wheel_cache_20261011/task_000001_1a03ebc5_native_marker_closure/manifest.json'

def utc():return datetime.now(timezone.utc).isoformat()

def main():
 load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
 for k in PROXY_NAMES:os.environ.pop(k,None)
 logger.remove();logger.disable('agentbay')
 OUTPUT.mkdir(parents=True,exist_ok=True)
 commands=[]
 for line in SOURCE.read_text().replace('\\\n',' ').splitlines():
  words=shlex.split(line)
  if words[:2]==['pip3','install']:commands.append(words[2:])
 requirements=[s for s in commands[0] if not s.startswith('-')]
 assert commands[1]==['--no-cache-dir','--index-url','https://download.pytorch.org/whl/cpu','torch','torchvision']
 meta=json.loads((ROOT/'artifacts/tmax_env_probe_task_000000_c19dda5b_build_compat_retry_20261011/native_build_progress.json').read_text())
 session=AgentBay().get(meta['vm_session']).session;session.link_url='';session.token=''
 result=session.command.run('sudo docker exec harbor-tmax-probe-task_000000_c19dda5b_build_compat_retry python3 -c '+shlex.quote(TARGET_PROGRAM),timeout_ms=30000)
 if result.exit_code:raise RuntimeError('Original owned c19 native target observation failed')
 native=json.loads(result.stdout or result.output)
 debug=OUTPUT/'native_pip_debug.txt';debug.write_text(native['pip_debug_stdout']+native['pip_debug_stderr'])
 lines=native['pip_debug_stdout'].splitlines();start=next(i for i,l in enumerate(lines) if l.startswith('Compatible tags:'))
 tags=[l.strip() for l in lines[start+1:] if len(l.strip().split('-'))==3]
 platforms=list(dict.fromkeys(t.rsplit('-',1)[1] for t in tags if not t.endswith('-any')))
 report=dict(phase='downloading_original_public_base_requirements',pid=os.getpid(),started_at=utc(),requirements=requirements,
  original_public_script=str(SOURCE),source_script_unchanged=True,original_cpu_torch_command=commands[1],cpu_torch_action='Reuse actual already-installed CPU wheel versions in original image; verify again after original base replay',
  native_python={k:v for k,v in native.items() if not k.startswith('pip_debug_')},native_compatible_tag_count=len(tags),
  target_platforms=platforms,target_abis=['cp310','abi3','none'],model_calls=0,hidden_tests_read=False,vm_session=meta['vm_session'],transport_attempts=[],
  unrelated_public_fixture_generation='No c19 post_install.sh replay or git changes',native_install_not_yet_validated=True)
 def save():(OUTPUT/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
 seed=json.loads(SEED.read_text())
 for row in seed['wheels']:
  p=Path(row['file']);shutil.copyfile(p,OUTPUT/p.name)
 versions=(CACHE/(TASK+'.package_versions.txt')).read_text().split('DPKG_PACKAGE_VERSIONS')[0]
 constraint=OUTPUT/'actual_original_image_installed_versions.constraints.txt'
 constraint.write_text(''.join(l+'\n' for l in versions.splitlines() if '==' in l))
 report['original_image_installed_versions_fixed']=constraint.read_text().splitlines();save()
 base=['/usr/bin/python3.10','-m','pip','download','--dest',str(OUTPUT),'--find-links',str(OUTPUT),'--constraint',str(constraint),
  '--index-url','https://pypi.org/simple','--only-binary=:all:','--python-version','3.10.12','--implementation','cp','--timeout','60','--retries','1']
 for abi in report['target_abis']:base+=['--abi',abi]
 for platform in platforms:base+=['--platform',platform]
 environment=os.environ.copy();environment['PYTHONPATH']=PIP_PATH
 needed=requirements
 for round_id in range(3):
  command=base+needed
  for fallback in (False,True):
   env=environment.copy()
   if fallback:env.update(http_proxy='http://127.0.0.1:7897',https_proxy='http://127.0.0.1:7897')
   attempt=dict(round=round_id,started_at=utc(),command=command,transport='bounded_localhost_fallback_after_actual_direct_failure' if fallback else 'default_all_six_proxy_env_unset',maximum_sec=900 if fallback else 600)
   stem=f'base_download_round{round_id}_'+('fallback' if fallback else 'direct')
   with (OUTPUT/(stem+'.stdout')).open('w') as out,(OUTPUT/(stem+'.stderr')).open('w') as err:
    try:code=subprocess.run(command,env=env,stdout=out,stderr=err,timeout=900 if fallback else 600).returncode
    except subprocess.TimeoutExpired:code=124
   attempt.update(return_code=code,ended_at=utc());report['transport_attempts'].append(attempt);save()
   if not code:break
  if code:report.update(phase='download_failure',ended_at=utc());save();return
  closure=audit(OUTPUT,report,debug)
  names={r['package'] for r in closure['wheels']}
  absent=[s for s in requirements if canonicalize_name(s) not in names]
  report.update(closure,missing_original_base_roots=absent);save()
  if closure['full_native_dependency_closure_passed'] and not absent:break
  needed=closure['missing_native_dependencies']+absent
  if closure['constraint_errors'] or not needed:break
 report.update(phase='ready_for_native_base_install' if closure['full_native_dependency_closure_passed'] and not absent else 'native_dependency_closure_failure',ended_at=utc())
 save();print(json.dumps(dict(phase=report['phase'],manifest=str(OUTPUT/'manifest.json'),root_count=len(requirements),wheel_count=len(report['wheels']),full_native_dependency_closure_passed=report['full_native_dependency_closure_passed'])),flush=True)

if __name__=='__main__':main()
