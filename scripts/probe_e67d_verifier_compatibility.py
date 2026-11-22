"""One owned zero-actor native original-runner compatibility diagnostic.

Training-only authorization: executes unchanged original tests on the source initial
image. It cannot recover any cleaned actor's score. No package upgrades or models.
"""
import asyncio,json,os,re,shlex,sys,time
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(ROOT));sys.path.insert(1,'/cpfs01/pnx/terminal-bench-2-1')
from dotenv import load_dotenv
from loguru import logger
from harbor.models.task.task import Task
from harbor.models.trial.paths import TrialPaths
from scripts.probe_tmax_training_environment import PublicDockerfileAgentBayEnvironment
from scripts.cache_tmax_native_training_images import import_native_image
NAME='tmax_e67d_original_verifier_compatibility_20261011'
TASK='task_000001_e67d5628'
CACHE=ROOT/'artifacts/tmax_native_training_image_cache_training5_20261011'
OUT=ROOT/'artifacts'/NAME
PROXIES=('http_proxy','https_proxy','all_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY')
class ExactOnly(PublicDockerfileAgentBayEnvironment):
    async def _pull_image(self,image):
        path=CACHE/(TASK+'.json');record=json.loads(path.read_text())
        if record.get('phase')!='ready' or not all(record.get(k) is True for k in ('native_task_canary_passed','fixtures_present','task_environment_ready')):
            raise RuntimeError('Exact source cache must be actually native ready')
        imported=await import_native_image(self,image,record)
        self.build_report=dict(phase='loaded_exact_original_native_archive',cache_record=str(path),**imported)
async def main():
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env');logger.remove();logger.disable('agentbay')
    for p in PROXIES:os.environ.pop(p,None)
    OUT.mkdir(exist_ok=True);paths=TrialPaths(OUT/'native');paths.mkdir()
    task=Task(ROOT/'data/tmax_executable_cohort16_tasks_20261011'/TASK)
    config=json.loads((ROOT/'artifacts/research-v8b-guide-vulnerable-secret-seed2026108800-remote148-20261011.json').read_text())
    kwargs=config['environment']['kwargs'].copy();kwargs.pop('hf_endpoint',None)
    kwargs.update(native_image_cache=CACHE,score_before_artifact_collection=False)
    env=ExactOnly(environment_dir=task.paths.environment_dir,environment_name='e67d-verifier-compat',session_id=NAME,trial_paths=paths,task_env_config=task.config.environment,**kwargs)
    report=dict(pid=os.getpid(),phase='starting',task=TASK,started_at=datetime.now(timezone.utc).isoformat(),model_calls=0,actor_calls=0,owned_diagnostic_vm_maximum=1,training_verifier_diagnostic_authorized=True,heldout_tests_read_uploaded_or_run=False,source_tests_unchanged=True,package_upgrade=False,old_actor_score_recovered=False,old_actor_cost_tokens_retained=16844,attempts=[],cleanup_complete=False)
    def save():(OUT/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    save();started=time.monotonic()
    metadata="import importlib.metadata as m,json,sys;print(json.dumps({'python':sys.version,'package_distributions':sorted([{'name':d.metadata['Name'],'version':d.version,'location':str(d.locate_file(''))} for d in m.distributions()],key=lambda x:(x['name'],x['location'],x['version'])),'pytest11_entrypoints':[{'name':e.name,'value':e.value} for e in m.entry_points(group='pytest11')]}))"
    try:
        await env.start(force_build=False)
        report.update(phase='exact_native_source_imported',vm_session=env._session.session_id,build_report=env.build_report);save()
        before=await env.exec('python3 -c '+shlex.quote(metadata),cwd='/',timeout_sec=60,user='root')
        (OUT/'native_packages_before.json').write_text(before.stdout);report['package_metadata_before_return_code']=before.return_code
        await env.upload_dir(task.paths.tests_dir,'/tests')
        await env.download_file('/tests/test.sh',OUT/'uploaded_original_test.sh')
        report['original_public_test_script_byte_equal']=(OUT/'uploaded_original_test.sh').read_bytes()==(task.paths.tests_dir/'test.sh').read_bytes()
        if not report['original_public_test_script_byte_equal']:raise RuntimeError('Original public test runner bytes changed')
        # Transfer original training tests without reading assertions; test.sh is
        # the public runner. Each invocation gets its own logs, never actor files.
        combinations=[('baseline',{}),('no_autoload',{'PYTEST_DISABLE_PLUGIN_AUTOLOAD':'1'}),('plain',{'PYTEST_ADDOPTS':'--assert=plain'}),('no_autoload_plain',{'PYTEST_DISABLE_PLUGIN_AUTOLOAD':'1','PYTEST_ADDOPTS':'--assert=plain'})]
        for name,flags in combinations:
            report['phase']='running_original_tests_'+name;save()
            await env.exec('rm -rf /logs/verifier; mkdir -p /logs/verifier',cwd='/',user='root',timeout_sec=30)
            command='unset '+ ' '.join(PROXIES+('PYTEST_DISABLE_PLUGIN_AUTOLOAD','PYTEST_ADDOPTS'))+'; '+''.join('export '+k+'='+shlex.quote(v)+'; ' for k,v in flags.items())+'bash /tests/test.sh > /tmp/e67d-diagnostic-'+name+'.stdout 2>&1; printf "%s\\n" "$?" > /tmp/e67d-diagnostic-'+name+'.exit'
            with env.with_default_user(task.config.verifier.user):
                result=await asyncio.wait_for(env.exec(command,cwd='/',timeout_sec=120),timeout=150)
            attempt_dir=OUT/name;attempt_dir.mkdir(exist_ok=True)
            await env.download_dir('/logs/verifier',attempt_dir/'verifier')
            outer=await env.exec('cat /tmp/e67d-diagnostic-'+name+'.exit',cwd='/',user='root',timeout_sec=30)
            # Save full original stdout privately; report only execution counts
            # and startup error class, never hidden assertion contents/rewards.
            stdout_path=attempt_dir/'verifier/test-stdout.txt';raw=stdout_path.read_text() if stdout_path.exists() else result.stdout
            counts={key:int(value) for value,key in re.findall(r'(\d+) (passed|failed|errors?|skipped|collected)',raw)}
            collected=re.findall(r'collected\s+(\d+)\s+items?',raw)
            row=dict(name=name,verifier_only_environment=flags,exec_return_code=result.return_code,script_exit=outer.stdout.strip(),stdout_path=str(stdout_path),counts=counts,collected=int(collected[-1]) if collected else counts.get('collected'),assertion_rewriting_alias_lineno_failure='required field "lineno" missing from alias' in raw,completed_test_execution=bool(counts.get('passed',0)+counts.get('failed',0)),score_recovery=False)
            report['attempts'].append(row);save()
        after=await env.exec('python3 -c '+shlex.quote(metadata),cwd='/',timeout_sec=60,user='root')
        (OUT/'native_packages_after.json').write_text(after.stdout)
        report['native_dependency_stack_unchanged']=json.loads(before.stdout)==json.loads(after.stdout)
        report['minimal_compatible_environment_candidates']=[r['name'] for r in report['attempts'] if r['completed_test_execution']]
        report['phase']='native_diagnostic_completed'
    except Exception as error:
        report.update(phase='diagnostic_failed',error=type(error).__name__+': '+str(error))
    finally:
        try:await env.stop(delete=True);report['cleanup_complete']=True
        except Exception as error:report['cleanup_error']=type(error).__name__+': '+str(error)
        report.update(ended_at=datetime.now(timezone.utc).isoformat(),native_elapsed_seconds=time.monotonic()-started,cloud_usd_known=False);save()
        print(str(OUT/'report.json'),flush=True)
if __name__=='__main__':asyncio.run(main())
