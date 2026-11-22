"""Five GLM benchmark comparisons; launch placement is recorded explicitly."""
import argparse
import copy
import fcntl
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import yaml

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sys.path.append(str(ROOT/'third_party/ClawArena/ClawArena-Team/src'))
sys.path.append(str(ROOT/'artifacts/clawarena_team_env_round305/lib/python3.12/site-packages'))
sys.path.append('/cpfs01/pnx/miniconda3/envs/tb2.1/lib/python3.12/site-packages')
from scripts import run_paper_baselines_round402 as common
from scripts.run_sentry_baseline_round400 import CONFIRM,write
from scripts.process_admission_round457 import admission_allowed

RUN=ROOT/'artifacts/glm_baselines_round403_20261027'
GLM=ROOT/'artifacts/glm53_terminal_round393_20261027'
PRIVATE=Path('/cpfs01/pnx/.codex_lhy/glm145_probe_private.json')
PY=ROOT/'.venvs/glm_runtime_round457/bin/python'


def prepare():
    plan_path=RUN/'plan.json'
    if plan_path.exists():return json.loads(plan_path.read_text())
    RUN.mkdir(parents=True,exist_ok=True)
    source=RUN/'terminal_source'
    shutil.copytree(GLM/'terminal_source',source,ignore=shutil.ignore_patterns('__pycache__'),dirs_exist_ok=True)
    for name in ['tb21_glm_base_round403.py','agentbay_key_pool_round395.py','tb21_cached_image_round396.py']:
        shutil.copyfile(ROOT/'power_agent'/name,source/'power_agent'/name)
    entry=source/'scripts/terminal_trial_entry_round335.py';text=entry.read_text()
    if 'install_agentbay_pool403' not in text:
        text=text.replace('from power_agent.publication_trace_round186 import',
            'from power_agent.agentbay_key_pool_round395 import install as install_agentbay_pool403\n'
            'install_agentbay_pool403()\nfrom power_agent.publication_trace_round186 import')
        entry.write_text(text)
    gateway=RUN/'gateway_source'
    shutil.copytree(CONFIRM/'gateway_source',gateway,ignore=shutil.ignore_patterns('__pycache__'),dirs_exist_ok=True)
    # Keep the frozen policies and official adapters; change model transport.
    for path in (gateway/'scripts').glob('*.py'):
        text=path.read_text().replace('sys.path.insert(0,str(ROOT))','sys.path.insert(0,str(Path(__file__).resolve().parents[1]))')
        text=text.replace('sys.path.insert(0, str(ROOT))','sys.path.insert(0,str(Path(__file__).resolve().parents[1]))')
        path.write_text(text)
    core=gateway/'scripts/clawarena_paired_proxy_round307.py';text=core.read_text()
    text=text.replace('import asyncio','import asyncio\nimport os',1)
    text=text.replace("MODEL = 'Qwen/Qwen3.5-35B-A3B'","MODEL = 'glm-5-fp8'")
    text=text.replace("'/cpfs01/models/Qwen/Qwen3.5-35B-A3B'","'/cpfs01/models/zai-org/GLM-5.3'")
    text=text.replace('EOS = [248046, 248044]','EOS = [154820, 154827, 154829]')
    text=text.replace("model_type='qwen3'","model_type='glm45'")
    text=text.replace(", 'qwen3_coder')",", 'glm47')")
    text=text.replace('payload = dict(input_ids=prefix+generated, sampling_params=sampling,',
        'payload = dict(input_ids=prefix+generated, sampling_params=sampling, require_reasoning=True,')
    text=text.replace('client.post(backend+path, json=payload)',
        "client.post(backend+path, json=payload, headers={'Authorization':'Bearer '+os.environ['GLM145_API_KEY']})")
    # Worker calls use the same GLM model and original fixed sampling policy.
    text=text.replace('started = time.monotonic()\n    backend = audit.get',
        "started = time.monotonic()\n    if path == '/v1/chat/completions': payload = dict(payload,model=MODEL)\n    backend = audit.get")
    core.write_text(text)
    entry=gateway/'scripts/research_sampling_gateway_round326.py';text=entry.read_text()
    text=text.replace('core = transport.core','core = transport.core\ntransport.ready_backends=lambda:[JOB["endpoint"]]')
    entry.write_text(text)
    registry=gateway/'scripts/shared_endpoint_actor_reservations.py'
    if registry.exists():
        text=registry.read_text();i=text.index('CAP_CONFIG=');j=text.index('\n',i)
        registry.write_text(text[:i]+f'CAP_CONFIG=Path({str(GLM/"endpoint_caps.json")!r})'+text[j:])
    for name in ['assets','skills_template.json']:
        target=RUN/name
        if not target.exists():target.symlink_to(CONFIRM/name,target_is_directory=name=='assets')
    template=RUN/'claw_template/thought05';template.mkdir(parents=True,exist_ok=True)
    original=ROOT/'artifacts/clawarena_team_method_round325_20261021/thought05'
    shutil.copyfile(original/'config.yaml',template/'config.yaml')
    config=yaml.safe_load((template/'config.yaml').read_text())
    for role in ['llm','vlm']:
        config['model_pool'][role]['model_id']='glm-5-fp8'
        config['model_pool'][role]['name']='GLM-5.3-'+role
    (template/'config.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
    model=json.loads((original/'main_model.json').read_text());model['main']['model_id']='glm-5-fp8'
    write(template/'main_model.json',model)
    tasks=dict(terminalbench=json.loads((GLM/'plan.json').read_text())['tasks'],
        skillsbench=json.loads((CONFIRM/'plan.json').read_text())['skills_jobs'][0]['tasks'],
        clawarena=json.loads((ROOT/'artifacts/clawarena_phase_exploration_round367_20261025/plan.json').read_text())['all_tasks'])
    profile=next(j['progress_profile'] for j in json.loads((CONFIRM/'plan.json').read_text())['skills_jobs'] if j['policy']=='typed_adaptive_stall')
    jobs=[]
    for index,(bench,policy) in enumerate([('terminalbench','fixed_base'),('clawarena','fixed_base'),
        ('clawarena','typed_adaptive_stall'),('skillsbench','fixed_base'),('skillsbench','typed_adaptive_stall')]):
        folder=RUN/'jobs'/(bench+'_'+policy+'_s111')
        job=dict(id=folder.name,benchmark=bench,policy=policy,seed=111,tasks=tasks[bench],
            endpoint='http://109.22.128.145:8000',model='GLM-5.3',served_model='glm-5-fp8',
            key_ids=['9a2e2d','600b0c','580916','798cc7'],port=20020+index,concurrency=4,
            shared_physical_slots=True,gateway_script=str(ROOT/'scripts/glm_gateway_round403.py'),
            sentry_playbook_path=str(folder/'unused_playbook.json'),actor_temperature=.6,
            total_output_budget=1000000000,source_snapshot=str(source),phase='queued',
            environment_image='imgc-0a9mg5mbmb15pawcw' if bench=='terminalbench' else
                'imgc-0ab5te9uyhwdo7lfe' if bench=='skillsbench' else None)
        if policy=='typed_adaptive_stall':job['progress_profile']=copy.deepcopy(profile)
        write(folder/'job.json',job);jobs.append(job)
    plan=dict(created=time.time(),jobs=jobs,planned_jobs=5,seed=111,model='GLM-5.3',
        baseline='original fixed base: T0.6, top_p0.95, top_k20, presence0; no recovery',
        method='frozen primary round375 configuration; GLM tokenizer/parser transport only',
        inference_endpoint='http://109.22.128.145:8000',max_physical_requests=8,
        existing_terminal_method_run=str(GLM/'typed_adaptive_stall_s111'),
        local_failure_independence_confirmed=False)
    write(plan_path,plan)
    return plan


def run_job(path):
    job=json.loads(path.read_text());folder=path.parent
    private=json.loads(PRIVATE.read_text());os.environ['GLM145_API_KEY']=private['key']
    common.RUN=RUN
    common.freeze=lambda *a,**k: RUN/'terminal_source'
    common.CLASSES['fixed_base']='power_agent.tb21_glm_base_round403:GLMBaseAgent'
    common.CLASSES['typed_adaptive_stall']='power_agent.tb21_glm_progress_round393:GLMProgressAgent'
    common.CLASSES['fixed_explore']='power_agent.tb21_glm_progress_round393:GLMProgressAgent'
    common.PY=Path('/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python')
    if job['benchmark']!='terminalbench':
        common.PY=PY
        from scripts import run_research_supplement_round326 as helper
        helper.CLAW=Path(job.get('claw_template_path', RUN/'claw_template'))
    with (folder/'coordinator.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        write(folder/'status.json',dict(phase='running',pid=os.getpid(),host=socket.gethostname(),started=time.time()))
        try:
            result=(common.terminal if job['benchmark']=='terminalbench' else common.gateway)(job,folder)
            write(folder/'status.json',dict(result,finished=time.time(),host=socket.gethostname()))
        except Exception as error:
            write(folder/'status.json',dict(phase='needs_attention',error=repr(error),finished=time.time()))
            raise


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true')
    parser.add_argument('--job',type=Path);args=parser.parse_args()
    if args.job:return run_job(args.job)
    plan=prepare()
    if not args.run:
        print(json.dumps(dict(plan=str(RUN/'plan.json'),jobs=[dict(benchmark=j['benchmark'],policy=j['policy'],tasks=len(j['tasks'])) for j in plan['jobs']])));return
    from scripts.shared_endpoint_actor_reservations import process_live
    with (RUN/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        class Adopted:
            def __init__(self,pid):self.pid=pid
            def poll(self):return None if process_live(self.pid) else 0
        active={};attempts={}
        for job in plan['jobs']:
            state_path=RUN/'jobs'/job['id']/'status.json'
            state=json.loads(state_path.read_text()) if state_path.exists() else {}
            if state.get('phase')=='running' and process_live(state.get('pid')):
                active[job['id']]=Adopted(state['pid'])
        while True:
            plan=json.loads((RUN/'plan.json').read_text())
            for name,child in list(active.items()):
                if child.poll() is not None:del active[name]
            done=[];attention=[]
            for job in plan['jobs']:
                folder=RUN/'jobs'/job['id'];path=folder/'status.json'
                state=json.loads(path.read_text()) if path.exists() else {}
                if state.get('phase')=='finished':done.append(job['id']);continue
                if job['id'] in active:continue
                if not admission_allowed():continue
                if state.get('phase')=='running' and process_live(state.get('pid')):continue
                if attempts.get(job['id'],0)>=2:
                    if time.time()-state.get('finished',0)<180:attention.append(job['id']);continue
                    attempts[job['id']]=0
                if len(active)>=plan.get('max_active_jobs',6):continue
                if state.get('phase')=='needs_attention' and time.time()-state.get('finished',0)<120:continue
                log=(folder/'coordinator.log').open('a')
                child=subprocess.Popen([str(PY),__file__,'--job',str(folder/'job.json')],cwd=ROOT,
                    stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT);log.close()
                active[job['id']]=child;attempts[job['id']]=attempts.get(job['id'],0)+1
            write(RUN/'queue_status.json',dict(at=time.time(),host=socket.gethostname(),pid=os.getpid(),
                active={k:v.pid for k,v in active.items()},finished=done,needs_attention=attention,
                queued=[j['id'] for j in plan['jobs'] if j['id'] not in active and j['id'] not in done],
                coordinator_local_failure_independent=False))
            if len(done)==len(plan['jobs']):break
            time.sleep(30)


if __name__=='__main__':main()
