"""Explicit public registry references avoid Docker Hub DNS fallback."""
import argparse
import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import sys

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path[:0]=[str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
from pnx.agentbay_env import AgentBayEnvironment


class ExplicitRegistryEnvironment(AgentBayEnvironment):
    async def start(self,force_build):
        await super().start(force_build)
        await self.verify_original_limits((self._container_name,))

    async def verify_original_limits(self,names):
        expected=(int(self.task_env_config.memory_mb*1024*1024),
                  int(self.task_env_config.cpus*1000000000))
        records=[]
        for name in names:
            result=await self._vm_exec('sudo docker inspect --format '+shlex.quote('{{.HostConfig.Memory}} {{.HostConfig.NanoCpus}}')+' '+shlex.quote(name),timeout_sec=20)
            actual=tuple(int(v) for v in result.stdout.strip().split())
            record=dict(container=name,actual=list(actual),expected=list(expected),passed=not result.return_code and actual==expected)
            records.append(record)
        path=self.trial_paths.trial_dir/'resource-readback.jsonl'
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('a') as stream:
            for record in records:stream.write(json.dumps(record)+'\n')
        if not all(record['passed'] for record in records):
            raise RuntimeError('Actual container CPU/memory differs from original task profile')

    def _container_process_override(self):
        before,after=super()._container_process_override()
        limits='--cpus '+shlex.quote(str(self.task_env_config.cpus))+' --memory '+shlex.quote(str(self.task_env_config.memory_mb)+'m')+' '
        return limits+before,after

    async def create_branch_set(self,*args,**kwargs):
        branches=await super().create_branch_set(*args,**kwargs)
        await self.apply_original_child_limits(branches)
        return branches

    async def apply_original_child_limits(self,branches):
        profile=await self._vm_exec('sudo docker inspect --format '+shlex.quote('{{.HostConfig.MemorySwap}}')+' '+shlex.quote(branches.base_container),timeout_sec=20)
        swap=int(profile.stdout.strip())
        for name in branches.branch_containers:
            command='sudo docker update --cpus '+shlex.quote(str(self.task_env_config.cpus))+' --memory '+shlex.quote(str(self.task_env_config.memory_mb)+'m')
            if swap>0:command+=' --memory-swap '+str(swap)
            result=await self._vm_exec(command+' '+shlex.quote(name),timeout_sec=30)
            if result.return_code:raise RuntimeError('Original task child CPU/memory limits were not applied')
        await self.verify_original_limits(branches.branch_containers)

    async def _pull_image(self,image):
        if not image:return
        errors=[]
        # The image contents are the original published tag. Only the public
        # registry transport and local alias change; no rebuild or package edit.
        for registry in ('docker.1panel.live','docker.1ms.run'):
            mirrored=registry+'/'+image.removeprefix('docker.io/')
            try:
                await super()._pull_image(mirrored)
                outcome=await self._vm_exec('sudo docker tag '+shlex.quote(mirrored)+' '+shlex.quote(image),timeout_sec=30)
                if outcome.return_code or not await self._image_is_ready(image):
                    raise RuntimeError('Explicit registry image alias was not created')
                self.logger.info('[round63] original public image loaded through explicit registry '+registry)
                return
            except Exception as error:
                errors.append(type(error).__name__+': '+str(error)[-1200:])
        raise RuntimeError('Explicit original-image transports failed: '+str(errors))


async def canary():
    from dotenv import load_dotenv
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy'):
        os.environ.pop(key,None)
    from loguru import logger
    logger.remove();logger.disable('agentbay')
    from harbor.models.task.task import Task
    from harbor.models.trial.paths import TrialPaths
    manifest=json.loads((ROOT/'artifacts/tb21_expanded_manifest_round61_20261013.json').read_text())
    row=next(r for r in manifest['rows']if r['task']=='write-compressor'and r['arm']=='base')
    config=json.loads(Path(row['configuration']).read_text());task=Task(Path(config['task']['path']))
    out=ROOT/'artifacts/tb21_explicit_registry_resource_canary_round64_20261013';out.mkdir(exist_ok=True)
    report=out/'proof.json';state=dict(pid=os.getpid(),phase='waiting_admission',model_calls=0,
        task=row['task'],original_failed_outcome=row['outcome'],hidden_tests_uploaded=False)
    def save():report.write_text(json.dumps(state,indent=2)+'\n')
    # This environment-only canary never imports or calls an actor/model. It
    # uses one separate preparation VM, not a model endpoint admission slot.
    state['model_actor_slots']=0
    save()
    kwargs=dict(config['environment']['kwargs'],registry_mirror='',pull_max_attempts=1)
    env=ExplicitRegistryEnvironment(environment_dir=task.paths.environment_dir,
        environment_name='tb21-explicit-registry-resource-canary',session_id='tb21-explicit-registry-resource-canary-round64',
        trial_paths=TrialPaths(out),task_env_config=task.config.environment,**kwargs)
    try:
        state['phase']='starting_original_public_image';save()
        await env.start(force_build=False)
        public=await env.exec('test -x /app/decomp -a -s /app/data.txt',user=env.default_user,timeout_sec=20)
        branches=await env.create_branch_set(2)
        profiles=[]
        for name in (branches.base_container,*branches.branch_containers):
            profile=await env._vm_exec('sudo docker inspect --format '+shlex.quote('{{.HostConfig.Memory}} {{.HostConfig.NanoCpus}}')+' '+shlex.quote(name),timeout_sec=20)
            profiles.append(profile.stdout.strip())
        expected=str(task.config.environment.memory_mb*1024*1024)+' '+str(task.config.environment.cpus*1000000000)
        state.update(phase='native_image_ready',public_fixtures_ready=public.return_code==0,
            native_CPU_memory=profiles,expected_CPU_memory=expected,original_image=task.config.environment.docker_image,
            passed=public.return_code==0 and all(p==expected for p in profiles))
        save()
    except Exception as error:
        state.update(phase='canary_error',passed=False,error=type(error).__name__+': '+str(error)[-2000:]);save()
    finally:
        await env.stop(delete=True)
        state.update(cleanup_complete=True,finished_at=datetime.now(timezone.utc).isoformat());save()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--canary',action='store_true');args=parser.parse_args()
    if args.canary:asyncio.run(canary())
