"""Register three detector controls and supervise their deferred SkillsBench jobs."""
import argparse
from dataclasses import asdict
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(ROOT))
from scripts import confirm_progress_method_round375 as confirmation
from scripts.explore_clawarena_phases_round367 import live
from power_agent.stall_baselines_round379 import BASELINES,RECIPES

R=ROOT/'artifacts/stall_baselines_round379_20261025'
ORIGINAL=confirmation.R
TB=confirmation.TB
CLAW=confirmation.CLAW


def read(path,default=None):
    return json.loads(path.read_text()) if Path(path).exists() else default


def write(path,value):
    confirmation.write(Path(path),value)


def freeze():
    for name in ('terminal_source','gateway_source'):
        source=R/name
        shutil.copytree(ORIGINAL/name,source,ignore=shutil.ignore_patterns('__pycache__'),dirs_exist_ok=True)
        shutil.copyfile(ROOT/'power_agent/stall_baselines_round379.py',source/'power_agent/stall_baselines_round379.py')
        policy=source/'power_agent/progress_sampling_round355.py'
        policy.write_text(policy.read_text()+'\nfrom power_agent.stall_baselines_round379 import StallBaselineController\nProgressController = StallBaselineController\n')
    source=R/'terminal_source'
    agent=source/'power_agent/tb21_progress_sampling_round355.py'
    text=agent.read_text().replace("            self.progress_records.append(dict(sample_id=turn.sample_id, **record))",
        "            from power_agent.stall_baselines_round379 import terminal_judge\n"
        "            self._llm.progress_controller.recent[-1].update(reasoning=turn.analysis[-2000:],plan=turn.plan[-1000:])\n"
        "            await terminal_judge(self)\n"
        "            record = dict(self._llm.progress_controller.last)\n"
        "            self.progress_records.append(dict(sample_id=turn.sample_id, **record))")
    text=text.replace('    async def run(self, instruction, environment, context):\n',
                      '    async def run(self, instruction, environment, context):\n        self._stall_objective = instruction\n')
    agent.write_text(text)
    source=R/'gateway_source'
    adapter=source/'power_agent/clawarena_progress_round371.py'
    text=adapter.read_text().replace('import json\n','import json\nimport os\n')
    text=text.replace("ProgressController('typed_adaptive_stall')", "ProgressController(os.environ['STALL_BASELINE_POLICY'])")
    text=text.replace("        controller=conversation['controller']", "        controller=conversation['controller']\n        self.current_controller=controller")
    adapter.write_text(text)
    gateway=source/'scripts/research_sampling_gateway_round326.py'
    text=gateway.read_text().replace('progress_adapter=None',"os.environ['STALL_BASELINE_POLICY']=JOB['policy']\nprogress_adapter=None")
    text=text.replace("        audit['progress_plan']=progress_adapter.plan(body['messages'])",
        "        audit['progress_plan']=progress_adapter.plan(body['messages'])\n"
        "        controller=progress_adapter.current_controller\n"
        "        if getattr(controller,'needs_judge',False):\n"
        "            from power_agent.stall_baselines_round379 import judge\n"
        "            async def detector_call(payload):\n"
        "                payload=dict(payload,model=core.MODEL)\n"
        "                return await physical(client,'/v1/chat/completions',payload,dict(audit,role='detector',phase='baseline_detector'))\n"
        "            objective=next((m.get('content','') for m in body['messages'] if m.get('role')=='user'),'')\n"
        "            trajectory=[m for m in body['messages'] if m.get('role') in ('assistant','tool')][-15:]\n"
        "            record=await judge(controller,objective,detector_call,trajectory)\n"
        "            core.emit('baseline_detector.jsonl',dict(audit,**record))\n"
        "            audit['progress_plan']=progress_adapter.plan(body['messages'])")
    gateway.write_text(text)
    # Keep the latest VM pacing/ownership fixes, without modifying any live snapshot.
    for package,files in {
        'scripts':['run_skillsbench_retry_round315.py','run_skillsbench_official_round310.py'],
        'power_agent':['agentbay_launch_round377.py','skills_vm_pool_round376.py'],
    }.items():
        for filename in files:shutil.copyfile(ROOT/package/filename,source/package/filename)
    helper=source/'scripts/run_research_supplement_round326.py'
    text=helper.read_text().replace("str(ROOT/'scripts/run_skillsbench_retry_round315.py')",
                                  "str(Path(__file__).with_name('run_skillsbench_retry_round315.py'))")
    helper.write_text(text)
    # Direct script children must import their snapshot's package, not ROOT.
    for path in (source/'scripts').glob('*.py'):
        text=path.read_text().replace('sys.path.insert(0,str(ROOT))','sys.path.insert(0,str(Path(__file__).resolve().parents[1]))')
        text=text.replace('sys.path.insert(0, str(ROOT))','sys.path.insert(0, str(Path(__file__).resolve().parents[1]))')
        path.write_text(text)


def prepare():
    if (R/'plan.json').exists():return read(R/'plan.json')
    R.mkdir(parents=True,exist_ok=True)
    freeze()
    for name in ('skills_template.json','assets'):
        target=R/name
        if not target.exists():target.symlink_to(ORIGINAL/name)
    template=read(ORIGINAL/'plan.json')['skills_jobs'][0]
    jobs=[]
    for name in BASELINES:
        jobs.append(dict(template,id=f'skills_{name}_s111',policy=name,seed=111,phase='queued',stage='external_detector_baseline',
                         progress_profile=asdict(RECIPES[name]),source_snapshot=str(R/'gateway_source')))
    plan=dict(at=confirmation.helper.now(),model='Qwen/Qwen3.5-35B-A3B',skills_jobs=jobs,
              vm_workers_per_batch=8,max_parallel_skills_batches=1,policies=list(BASELINES),
              description='Three Sentry-inspired detector controls; not full Sentry/playbook reproduction.',
              gate='Current round375 primary full runs finish before new baseline intake.',
              fidelity='Same frozen sampling parameters, prompts, tasks, verifiers and budgets; only detector differs.',
              auxiliary_costs='LLM gate uses same backend, physical8-slot admission and logs every request; TB charges output budget; wall time includes detection.',
              detector='5 public cycles; LLM T0/max384, on heuristic suspicion or every5th cycle. No repair advice or hidden reward.',
              control_reuse='Existing fixed_explore and frozen primary; no new control reruns.')
    write(R/'plan.json',plan)
    return plan


def register():
    plan=prepare()
    add=read(TB/'additional_jobs.json',dict(jobs=[]))
    for name in BASELINES:
        job=confirmation.tb_job('typed_adaptive_stall',111)
        job.update(id=f'baseline379_{name}_s111',policy=name,recipe=asdict(RECIPES[name]),
                   source_snapshot=str(R/'terminal_source'),stage='full',scope='full',priority=1,
                   task_endpoints={t:confirmation.ENDPOINTS[i%8] for i,t in enumerate(job['tasks'])})
        if not any(j['id']==job['id'] for j in add['jobs']):add['jobs'].append(job)
    write(TB/'additional_jobs.json',add)
    add=read(CLAW/'additional_profiles_round375.json',dict(profiles=[],force_full=[],seed_controls={}))
    for name in BASELINES:
        profile=dict(name=f'baseline379_{name}_s111',policy=name,seed=111,scope='full',stage='external_detector_baseline',
                     recipe=asdict(RECIPES[name]),source_snapshot=str(R/'gateway_source'))
        if not any(p['name']==profile['name'] for p in add['profiles']):add['profiles'].append(profile)
    write(CLAW/'additional_profiles_round375.json',add)
    write(R/'registration.json',dict(at=confirmation.helper.now(),policies=list(BASELINES),
          new_batches=9,new_units=3*(89+81+19),terminalbench_addition=str(TB/'additional_jobs.json'),
          clawarena_addition=str(CLAW/'additional_profiles_round375.json'),skills_plan=str(R/'plan.json')))
    return plan


def skills_worker(identifier):
    readiness = R/'readiness'
    if not readiness.exists():
        readiness.symlink_to(ORIGINAL/'readiness', target_is_directory=True)
    confirmation.R=R
    # Import the frozen helper in the coordinator before it launches child scripts.
    import scripts
    scripts.__path__ = [str(R/'gateway_source/scripts'), *scripts.__path__]
    sys.modules.pop('scripts.run_research_supplement_round326',None)
    if hasattr(scripts,'run_research_supplement_round326'):del scripts.run_research_supplement_round326
    from scripts import run_research_supplement_round326 as helper
    confirmation.helper=helper
    confirmation.skills_worker(identifier)


def run():
    register()
    with (R/'director.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            plan=read(R/'plan.json')
            from power_agent.experiment_priority_round376 import primary_pending
            for job in plan['skills_jobs']:
                if job['phase']=='running' and not live(job.get('pid')):
                    result=read(R/'jobs'/job['id']/'terminal.json',{})
                    job['phase']=result.get('phase','needs_attention')
            active=sum(j['phase']=='running' for j in plan['skills_jobs'])
            primary_gate = primary_pending() and not plan.get('release_after_primary_infrastructure_block', False)
            if not primary_gate and active<plan['max_parallel_skills_batches']:
                for job in plan['skills_jobs']:
                    if job['phase']!='queued':continue
                    write(R/'plan.json',plan)
                    child=confirmation.spawn([confirmation.PYTHON,Path(__file__),'--skills-worker',job['id']],
                                             R/'jobs'/job['id']/'worker.log')
                    job.update(phase='running',pid=child.pid)
                    break
            write(R/'plan.json',plan)
            write(R/'status.json',dict(at=confirmation.helper.now(),pid=__import__('os').getpid(),
                                      phase='deferred_primary' if primary_gate else 'running',
                                      skills_jobs=[dict(id=j['id'],phase=j['phase']) for j in plan['skills_jobs']]))
            time.sleep(15)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--register',action='store_true');p.add_argument('--skills-worker')
    args=p.parse_args()
    if args.register:
        register();print(json.dumps(read(R/'registration.json')))
    elif args.skills_worker:skills_worker(args.skills_worker)
    else:run()
