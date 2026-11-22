"""Exercise the exact guide filesystem fork on a disposable public task VM."""
import asyncio,json,os,shlex,time
from pathlib import Path
from dotenv import load_dotenv
from loguru import logger
from harbor.models.task.task import Task
from harbor.models.trial.paths import TrialPaths
from power_agent.rotating_mirror_environment import RefillAgentBayEnvironment
from power_agent.practical_experience_mh import PracticalExperienceMH
from power_agent.artifact_mcmc_power import ArtifactMCMCPower

ROOT=Path('/cpfs01/pnx/power_agent')
TEMPLATE=ROOT/'artifacts/research-v8b-guide-vulnerable-secret-seed2026108800-remote148-20261011.json'
RESOURCE_FIELDS=('Memory','MemorySwap','NanoCpus','CpuQuota','CpuPeriod','CpusetCpus','PidsLimit')
async def inspect(actor,container):
    raw=await actor._command('sudo docker inspect '+shlex.quote(container))
    data=json.loads(raw)[0]
    return {k:data['HostConfig'].get(k) for k in RESOURCE_FIELDS}
async def main():
    logger.remove(); load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    os.environ['NO_PROXY']=os.environ.get('NO_PROXY','')+',agentbay.cn-hangzhou.aliyuncs.com'
    os.environ['no_proxy']=os.environ['NO_PROXY']
    config=json.loads(TEMPLATE.read_text()); task=Task(Path('/cpfs01/pnx/terminal-bench-2-1/tasks/distribution-search'))
    paths=TrialPaths(ROOT/'artifacts/paired_guide_native_fork_20261011');paths.mkdir()
    env=RefillAgentBayEnvironment(environment_dir=task.paths.environment_dir,environment_name='paired-guide-canary',session_id='paired-guide-canary-20261011',trial_paths=paths,task_env_config=task.config.environment,**config['environment']['kwargs'])
    actor=PracticalExperienceMH(logs_dir=paths.agent_dir,model_name=config['agents'][0]['model_name'],**config['agents'][0]['kwargs'])
    actor._environment=env;actor._checkpoint_images=set();actor._live_images={};actor._saved_live_containers=set();actor._completed_candidates=[]
    report={'phase':'starting','benchmark_reward_claim':False,'model_calls':0,'process_memory_restored':False};output=paths.trial_dir/'report.json'
    def save():output.write_text(json.dumps(report,indent=2)+'\n')
    save();branches=None
    try:
        print('NATIVE_CANARY_START',flush=True);await env.start(force_build=False);report['vm_session']=env._session.session_id;report['phase']='shell_setup';save()
        await actor.setup(env);hostname=await env._inspect_branch_parent_hostname(env._container_name)
        branches=await env.create_branch_set(2);actor._live_images={i:branches.snapshot_image for i in (0,1)}
        session=await actor._open_session(branches,0,'/app')
        await session.send_keys(["printf 'shared-prefix\\n' > /app/paired-canary-file",'Enter'],min_timeout_sec=.5);await session.get_incremental_output()
        report['original_resources']=await inspect(actor,env._container_name)
        report['primary_resources']=await inspect(actor,branches.branch_containers[0])
        shell=await env._capture_idle_tmux_shell_state(branches.branch_containers[0],actor.name(),branches.token+'-canaryA');await session.get_incremental_output()
        actor._turn_work=[];checkpoint=await ArtifactMCMCPower._save_checkpoint(actor,branches,0,session,4)
        await env._pause_branch_parent(branches.branch_containers[0])
        child=await actor._fork_checkpoint(branches,1,checkpoint,hostname)
        copied=await env._capture_idle_tmux_shell_state(branches.branch_containers[1],actor.name(),branches.token+'-canaryB');await child.get_incremental_output()
        report['shell_differing_fields']=shell.differing_fields(copied)
        report['child_resources']=await inspect(actor,branches.branch_containers[1])
        report['resources_equal']=report['primary_resources']==report['child_resources'];save()
        await env._unpause_branch_parent(branches.branch_containers[0])
        for i,value in ((0,'primary'),(1,'secondary')):
            view=(session if i==0 else child).environment
            result=await view.exec("test \"$(cat /app/paired-canary-file)\" = shared-prefix && printf "+shlex.quote(value)+" > /app/paired-canary-file")
            if result.return_code:raise RuntimeError('shared-prefix copy failed')
        values=[]
        for view in (session.environment,child.environment):values.append((await view.exec('cat /app/paired-canary-file')).stdout.strip())
        report['independent_file_values']=values;report['file_isolation_passed']=values==['primary','secondary']
        report['passed']=report['file_isolation_passed'] and report['resources_equal'] and not report['shell_differing_fields']
        report['phase']='completed';save();print('NATIVE_CANARY_RESULT',json.dumps(report),flush=True)
    except BaseException as error:
        report.update(phase='error',passed=False,error=f'{type(error).__name__}: {error}');save();raise
    finally:
        if branches is not None:await env.discard_branch_set(branches)
        await env.stop(delete=True);report['cleanup_complete']=True;save()
if __name__=='__main__':asyncio.run(main())
