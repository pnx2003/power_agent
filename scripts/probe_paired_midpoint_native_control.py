"""One zero-actor native control of midpoint pause/resume and CPU/memory.

Archived response objects and declared synthetic token charges exercise the
barrier; the public background counter tests owned process freezing. This does
not generate agent trajectories or validate a learned continuation value.
"""
import argparse
import asyncio
import json
import os
import shlex
import time
from pathlib import Path
from types import SimpleNamespace

from dotenv import load_dotenv
from loguru import logger
from harbor.models.task.task import Task
from harbor.models.trial.paths import TrialPaths
from scripts.paired_external_collection_support import ROOT, TEMPLATE, module, cache_record, CachedOnlyExternalEnvironment, head_module
from scripts.probe_paired_midpoint_barrier_offline import SOURCE, mid_module, native_response, actor, turn


async def main(args):
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for name in ['http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'all_proxy']:
        os.environ.pop(name, None)
    logger.remove(); logger.disable('agentbay')
    task = Task(args.task_root/args.task)
    cache_path, cache = cache_record(task, args.native_image_cache)
    paths = TrialPaths(ROOT/'artifacts'/args.name); paths.mkdir()
    configuration = json.loads(TEMPLATE.read_text())
    kwargs = configuration['environment']['kwargs'].copy(); kwargs.pop('hf_endpoint', None)
    kwargs.update(native_image_cache=args.native_image_cache, score_before_artifact_collection=False)
    environment = CachedOnlyExternalEnvironment(environment_dir=task.paths.environment_dir,
        environment_name='midpoint-native-control', session_id=args.name, trial_paths=paths,
        task_env_config=task.config.environment, **kwargs)
    helper = module.PairedGuideCollector(logs_dir=paths.agent_dir,
        model_name=configuration['agents'][0]['model_name'], collection_enabled=False,
        collection_inherit_host_resources=True, **configuration['agents'][0]['kwargs'])
    helper._environment = environment
    helper._checkpoint_images = set(); helper._live_images = {}; helper._saved_live_containers = set()
    report = dict(phase='starting', started_at=time.time(), pid=os.getpid(), task=args.task,
        cache_record=str(cache_path), passed=False, cleanup_complete=False,
        model_calls=0, actor_calls=0, hidden_tests_uploaded_or_run=False,
        native_continuation_value_or_policy_distribution_verified=False,
        resource_charges_are_declared_synthetic_fixtures=True)
    output = paths.trial_dir/'report.json'
    def save(): output.write_text(json.dumps(report, indent=2)+'\n')
    save(); branches = None
    try:
        await environment.start(force_build=False)
        report.update(phase='native_imported', vm_session=environment._session.session_id,
                      native_import_validated=environment.build_report['native_import_validated'])
        save(); await helper.setup(environment)
        branches = await environment.create_branch_set(2)
        helper._live_images = {i: branches.snapshot_image for i in [0,1]}
        sessions = [await helper._open_session(branches, i, '/') for i in [0,1]]
        profiles = [await helper._resources(name) for name in [environment._container_name, *branches.branch_containers]]
        report['actual_resource_profiles'] = profiles
        if not (profiles[0]==profiles[1]==profiles[2]
                and profiles[0]['Memory']==int(task.config.environment.memory_mb)*1024**2
                and profiles[0]['NanoCpus']==int(float(task.config.environment.cpus)*1e9)):
            raise RuntimeError('Actual native root/branch CPU/memory mismatch')
        counter = "import os,time\ni=0\nwhile True:\n i+=1\n open('/tmp/midpoint-counter.tmp','w').write(str(i))\n os.replace('/tmp/midpoint-counter.tmp','/tmp/midpoint-counter.txt')\n time.sleep(.05)\n"
        command = 'nohup python3 -u -c '+shlex.quote(counter)+' </dev/null >/tmp/midpoint-counter.log 2>&1 & echo $!'
        for session in sessions:
            result = await session.environment.exec(command)
            if result.return_code:
                raise RuntimeError('Public background counter failed to start')
        await asyncio.sleep(.3)
        actors = [actor(0,8192), actor(0,8192)]
        deadline=time.monotonic()+task.config.agent.timeout_sec
        for role, branch in enumerate(actors):
            branch._sampling_deadline=deadline
            branch._environment=environment; branch._branches=branches
            branch.logs_dir=paths.agent_dir if role==0 else paths.trial_dir/'secondary'/'agent'
            branch.logs_dir.mkdir(parents=True,exist_ok=True)
        actors[0]._collection_save=lambda: paths.trial_dir.joinpath('collection-control.json').write_text(json.dumps(actors[0].collection,indent=2)+'\n')
        saved=json.loads((SOURCE/'collection.json').read_text())
        head=head_module.HeadBarrier(*actors)
        for role,branch in enumerate(actors):branch.returned_budget.charge(saved['head_records'][str(role)]['cost'])
        await asyncio.gather(*(head.arrive(i,native_response(saved['head_records'][str(i)]['response'])) for i in [0,1]))
        midpoint=mid_module.MidpointBarrier(*actors); midpoint.initialize()
        for branch, cost in zip(actors,[1024,2304]):branch.returned_budget.charge(cost)
        history=[turn(r)for r in json.loads((SOURCE/'secondary/public-history.json').read_text())]
        index=next(i for i in range(len(history))if module.action_counts(history[:i])[0]==4)
        state=SimpleNamespace(turns=history[:index],partial=None)
        response=history[index].response; chat=SimpleNamespace(messages=[dict(role='user',content='Zero-actor native control')])
        async def read_counter(role):
            command='sudo docker cp '+shlex.quote(branches.branch_containers[role]+':/tmp/midpoint-counter.txt')+' /tmp/midpoint-control-read-'+str(role)+' && cat /tmp/midpoint-control-read-'+str(role)
            return int((await helper._command(command)).strip())
        first=asyncio.create_task(midpoint.arrive(0,state,chat,history[index].input_prompt,response,False))
        until=time.monotonic()+60
        while 0 not in midpoint.arrivals:
            if first.done():await first
            if time.monotonic()>=until:raise TimeoutError('First native pause not acknowledged')
            await asyncio.sleep(.05)
        report.update(phase='first_native_container_paused',first_waiter_live=not first.done());save()
        paused_before=await read_counter(0); running_before=await read_counter(1)
        await asyncio.sleep(.3)
        paused_after=await read_counter(0); running_after=await read_counter(1)
        if paused_before!=paused_after or running_after<=running_before:
            raise RuntimeError('Actual process freeze/independent running control failed')
        second=asyncio.create_task(midpoint.arrive(1,state,chat,history[index].input_prompt,response,False))
        returned=await asyncio.gather(first,second)
        if not all(r is response for r in returned):raise RuntimeError('Barrier replaced raw response')
        after_resume=[await read_counter(i) for i in [0,1]]
        await asyncio.sleep(.3)
        later=[await read_counter(i) for i in [0,1]]
        if not all(b>a for a,b in zip(after_resume,later)):
            raise RuntimeError('Native owned processes did not resume')
        report.update(phase='completed', passed=True, paused_counter_values=[paused_before,paused_after],
            nonpaused_control_values=[running_before,running_after], resumed_counter_values=[after_resume,later],
            actual_both_resume_verified=actors[0].collection['midpoint_all_owned_containers_resumed'],
            common_remaining_tokens=actors[0].collection['midpoint_common_remaining_tokens'],
            scope='Actual owned native container pause/resume, process retention and resource profiles; archived responses/synthetic accounting, not a model rollout or deployment gain')
        save()
    except BaseException as error:
        report.update(phase='error',error=f'{type(error).__name__}: {error}');save();raise
    finally:
        if branches is not None:await environment.discard_branch_set(branches)
        await environment.stop(delete=True)
        report.update(cleanup_complete=True,ended_at=time.time(),elapsed_seconds=time.time()-report['started_at'],cloud_USD_known=False)
        save()
    print(json.dumps(dict(passed=report['passed'],report=str(output),cleanup_complete=report['cleanup_complete'])))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task-root',type=Path,required=True)
    parser.add_argument('--task',required=True)
    parser.add_argument('--native-image-cache',type=Path,required=True)
    parser.add_argument('--name',required=True)
    asyncio.run(main(parser.parse_args()))
