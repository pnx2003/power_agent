"""Zero-model external exact-image fork and actual CPU/memory canary."""
import argparse,asyncio,json,os,shlex,sys,time
from pathlib import Path
sys.path.insert(0,'/cpfs01/pnx/power_agent')
from scripts.paired_external_collection_support import ROOT,TEMPLATE,module,cache_record,CachedOnlyExternalEnvironment
from dotenv import load_dotenv
from loguru import logger
from harbor.models.task.task import Task
from harbor.models.trial.paths import TrialPaths

async def main(args):
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env');logger.remove();logger.disable('agentbay')
    for name in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY'):os.environ.pop(name,None)
    task=Task(Path(args.task_root)/args.task)
    record_path,record=cache_record(task,args.native_image_cache)
    paths=TrialPaths(ROOT/'artifacts'/args.name);paths.mkdir()
    config=json.loads(TEMPLATE.read_text());kwargs=config['environment']['kwargs'].copy();kwargs.pop('hf_endpoint',None)
    kwargs.update(native_image_cache=Path(args.native_image_cache),score_before_artifact_collection=False)
    environment=CachedOnlyExternalEnvironment(environment_dir=task.paths.environment_dir,environment_name='external-paired-canary',
        session_id=args.name,trial_paths=paths,task_env_config=task.config.environment,**kwargs)
    actor=module.PairedGuideCollector(logs_dir=paths.agent_dir,model_name=config['agents'][0]['model_name'],
        collection_enabled=False,collection_inherit_host_resources=True,**config['agents'][0]['kwargs'])
    actor._environment=environment;actor._checkpoint_images=set();actor._live_images={};actor._saved_live_containers=set();actor._completed_candidates=[]
    report=dict(phase='starting',task=args.task,cache_record=str(record_path.resolve()),model_calls=0,
        collection_capture_batches=args.capture_batches,
        hidden_tests_uploaded=False,process_memory_restored=False,cleanup_complete=False,passed=False)
    output=paths.trial_dir/'report.json'
    def save():output.write_text(json.dumps(report,indent=2)+'\n')
    save();branches=None;primary_paused=False
    try:
        print('EXTERNAL_FORK_CANARY_START',args.task,flush=True)
        await environment.start(force_build=False)
        report.update(phase='native_import_and_preparation_complete',vm_session=environment._session.session_id,
            native_import_validated=environment.build_report['native_import_validated'],build_report=environment.build_report)
        save();await actor.setup(environment)
        if args.task=='task_000002_81d660f3':
            # Read-only native runtime evidence, not a manager/fixture repair.
            command="""python3 - <<'PY'
import json,subprocess
from pathlib import Path
rows={}
for name,argv in [('pid1',['cat','/proc/1/comm']),('root_user_manager',['systemctl','--user','is-system-running']),('task_user_manager',['runuser','-u','user','--','systemctl','--user','is-system-running'])]:
    try:
        r=subprocess.run(argv,capture_output=True,text=True,timeout=15)
        rows[name]={'return_code':r.returncode,'stdout':r.stdout,'stderr':r.stderr}
    except Exception as e:rows[name]={'error':str(e)}
rows['task_user_unit_directory_present']=Path('/home/user/.config/systemd/user').is_dir()
print(json.dumps(rows))
PY"""
            result=await environment.exec(command,cwd='/',timeout_sec=60)
            report['public_runtime_readonly_evidence']=dict(return_code=result.return_code,stdout=result.stdout,stderr=result.stderr,
                scope='Read-only PID1 and systemctl user-manager observations. Package/unit presence alone does not establish a runnable original user manager; no source, fixture or manager mutation.')
            save()
        if args.capture_batches==0:
            await environment.exec("printf 'shared-prefix\\n' > /tmp/paired-external-canary-file",cwd='/',timeout_sec=30)
        branches=await environment.create_branch_set(2)
        actor._live_images={i:branches.snapshot_image for i in (0,1)}
        session=await actor._open_session(branches,0,'/')
        if args.capture_batches==4:
            await session.send_keys(["printf 'shared-prefix\\n' > /tmp/paired-external-canary-file",'Enter'],min_timeout_sec=.5)
            await session.get_incremental_output()
        shell=await environment._capture_idle_tmux_shell_state(branches.branch_containers[0],actor.name(),branches.token+'-canaryA')
        await session.get_incremental_output();actor._turn_work=[]
        if args.capture_batches==0:
            checkpoint=module.ArtifactCheckpoint(branches.snapshot_image,'/',0)
            report['initial_existing_root_checkpoint_reused']=True
        else:
            checkpoint=await module.ArtifactMCMCPower._save_checkpoint(actor,branches,0,session,4)
        await environment._pause_branch_parent(branches.branch_containers[0]);primary_paused=True
        child=await actor._fork_checkpoint(branches,1,checkpoint,await environment._inspect_branch_parent_hostname(branches.branch_containers[0]))
        copied=await environment._capture_idle_tmux_shell_state(branches.branch_containers[1],actor.name(),branches.token+'-canaryB')
        await child.get_incremental_output()
        report['shell_differing_fields']=shell.differing_fields(copied)
        report['original_resources']=await actor._resources(environment._container_name)
        report['primary_resources']=await actor._resources(branches.branch_containers[0])
        report['secondary_resources']=await actor._resources(branches.branch_containers[1])
        report['actual_resources_equal']=report['original_resources']==report['primary_resources']==report['secondary_resources']
        report['actual_cpu_memory_enforced']=report['original_resources']['Memory']==int(task.config.environment.memory_mb)*1024**2 and report['original_resources']['NanoCpus']==int(float(task.config.environment.cpus)*1e9)
        await environment._unpause_branch_parent(branches.branch_containers[0]);primary_paused=False
        cgroups={}
        for name,view,value in (('primary',session.environment,'primary'),('secondary',child.environment,'secondary')):
            result=await view.exec("test \"$(cat /tmp/paired-external-canary-file)\" = shared-prefix && printf "+shlex.quote(value)+" > /tmp/paired-external-canary-file")
            if result.return_code:raise RuntimeError('Filesystem checkpoint did not preserve shared prefix')
            result=await view.exec('for f in /sys/fs/cgroup/memory.max /sys/fs/cgroup/cpu.max /sys/fs/cgroup/memory/memory.limit_in_bytes /sys/fs/cgroup/cpu/cpu.cfs_quota_us /sys/fs/cgroup/cpu/cpu.cfs_period_us; do if test -f "$f"; then printf "%s=" "$f"; cat "$f"; fi; done')
            cgroups[name]=dict(return_code=result.return_code,stdout=result.stdout)
        report['cgroup_evidence']=cgroups
        kernel_matches={}
        for name,data in cgroups.items():
            fields=dict(line.split('=',1) for line in (data['stdout'] or '').splitlines() if '=' in line)
            memory=fields.get('/sys/fs/cgroup/memory.max',fields.get('/sys/fs/cgroup/memory/memory.limit_in_bytes'))
            if '/sys/fs/cgroup/cpu.max' in fields:
                quota,period=fields['/sys/fs/cgroup/cpu.max'].split()
            else:
                quota,period=fields.get('/sys/fs/cgroup/cpu/cpu.cfs_quota_us'),fields.get('/sys/fs/cgroup/cpu/cpu.cfs_period_us')
            kernel_matches[name]=memory==str(int(task.config.environment.memory_mb)*1024**2) and quota not in (None,'max') and period is not None and int(quota)/int(period)==float(task.config.environment.cpus)
        report['branch_kernel_limits_match_declared_resources']=kernel_matches
        values=[(await view.exec('cat /tmp/paired-external-canary-file')).stdout.strip() for view in (session.environment,child.environment)]
        report['independent_file_values']=values
        report['passed']=values==['primary','secondary'] and not report['shell_differing_fields'] and report['actual_resources_equal'] and report['actual_cpu_memory_enforced'] and all(kernel_matches.values())
        report['phase']='completed';save()
    except BaseException as error:
        report.update(phase='error',error=f'{type(error).__name__}: {error}');save();raise
    finally:
        if primary_paused:await environment._unpause_branch_parent(branches.branch_containers[0])
        if branches is not None:await environment.discard_branch_set(branches)
        await environment.stop(delete=True);report['cleanup_complete']=True;save()
        print('EXTERNAL_FORK_CANARY_RESULT',json.dumps(report),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task-root',type=Path,required=True);parser.add_argument('--task',required=True)
    parser.add_argument('--native-image-cache',type=Path,required=True);parser.add_argument('--name',required=True)
    parser.add_argument('--capture-batches',type=int,choices=(0,4),default=4)
    asyncio.run(main(parser.parse_args()))
