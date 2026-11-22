"""Fixed two-machine development screen after resource and native-ABI repair."""
import argparse
import asyncio
from collections import Counter
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

ROOT=Path('/cpfs01/pnx/power_agent')
TAG='round68_20261013'
SOURCE=ROOT/'artifacts'/('tb21_two_machine_source_'+TAG)
MANIFEST=ROOT/'artifacts'/('tb21_two_machine_manifest_'+TAG+'.json')
STATE=ROOT/'artifacts'/('tb21_two_machine_queue_'+TAG+'.json')
PYTHON='/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python'
TASKS=Path('/cpfs01/pnx/terminal-bench-2-1/tasks')
ARMS=('base','direct','memory','prefill','prefill_mh128','ratio128')
ENDPOINTS=('http://127.0.0.1:18600/v1','http://109.22.128.145:18600/v1')

def stamp():return datetime.now(timezone.utc).isoformat()
def write(path,data):
    path=Path(path);temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data,indent=2,ensure_ascii=False,default=str)+'\n');temporary.replace(path)

def prepare():
    if MANIFEST.exists():return json.loads(MANIFEST.read_text())
    previous=json.loads((ROOT/'artifacts/tb21_expanded_manifest_round61_20261013.json').read_text())
    tasks=previous['screen_tasks'][:12]
    shutil.copytree(ROOT/'power_agent',SOURCE/'power_agent',ignore=shutil.ignore_patterns('__pycache__'))
    (SOURCE/'scripts').mkdir()
    for script in ('tb21_two_machine_round68.py','tb21_registry_recovery_round63.py','shared_endpoint_actor_reservations.py'):
        shutil.copyfile(ROOT/'scripts'/script,SOURCE/'scripts'/script)
    memory=SOURCE/'compiled_training_experience.json'
    shutil.copyfile(ROOT/'artifacts/v79_sampling_source_20261007/compiled_training_experience.json',memory)
    configurations=ROOT/'artifacts'/('tb21_two_machine_configs_'+TAG);configurations.mkdir()
    trials=ROOT/'artifacts'/('tb21_two_machine_trials_'+TAG)
    rows=[]
    specs=[(task,arm,2026106101,ENDPOINTS[i%2],'screen12')for i,task in enumerate(tasks)for arm in ARMS]
    specs=[('openssl-selfsigned-cert',arm,2026106800,endpoint,'qualification')for endpoint in ENDPOINTS for arm in ('base','ratio128')]+specs
    for task,arm,seed,endpoint,stage in specs:
        old=next(row for row in previous['rows']if row['task']==task and row['arm']=='base')
        config=json.loads(Path(old['configuration']).read_text())
        host='local'if endpoint==ENDPOINTS[0]else'remote145'
        name=f'tb21-{arm}-{task}-{host}-seed{seed}-{TAG}'
        config.update(trial_name=name,trials_dir=str(trials))
        config['agent'].update(name='tb21-two-machine-ratio-round68',import_path='power_agent.tb21_completion_aware_round68:CompletionAwareTB21Agent',concurrency_group=name)
        config['agent']['kwargs'].update(experiment_arm=arm,api_base=endpoint,sampling_seed=seed,experience_index_path=str(memory))
        config['environment']['import_path']='scripts.tb21_registry_recovery_round63:ExplicitRegistryEnvironment'
        config['environment']['kwargs'].update(registry_mirror='',pull_max_attempts=1)
        path=configurations/(name+'.json');write(path,config)
        public=SOURCE/'task_public_inputs'/task;public.mkdir(parents=True,exist_ok=True)
        for filename in ('task.toml','instruction.md'):shutil.copyfile(TASKS/task/filename,public/filename)
        rows.append(dict(name=name,task=task,arm=arm,seed=seed,endpoint=endpoint,stage=stage,pool='validation'if arm!='base'else'full',configuration=str(path),outcome=str(trials/name/'outcome.json'),phase='registered'))
    old_qualification=json.loads((ROOT/'artifacts/tb21_two_machine_manifest_round65_20261013.json').read_text())
    for i,row in enumerate(rows):
        if row['stage']=='qualification'and row['arm']=='base':
            saved=next(r for r in old_qualification['rows']if r['stage']=='qualification'and r['arm']=='base'and r['endpoint']==row['endpoint'])
            outcome=json.loads(Path(saved['outcome']).read_text())
            if not(outcome.get('actual_resources_verified')and outcome.get('output_charge_verified')and outcome.get('cleanup_complete')):raise RuntimeError('Existing common base qualification invalid')
            rows[i]=dict(saved,phase='driver_terminal',reused_common_base_qualification=True)
    record=dict(created_at=stamp(),tasks=tasks,arms=ARMS,rows=rows,source_snapshot=str(SOURCE),fixed_before_new_grades=True,old_resource_unlimited_scores_reused=False,original_task_CPU_memory_checked_inside_actual_VM=True,physical_generation_cap=16384,original_task_timeouts=True,hidden_verifier_online=False,Fable_calls=0,per_endpoint_maximum=8,pool_limits=dict(full=4,validation=4),qualification_is_mechanical_not_reward_selection=True,common_base_qualification_reused_only_as_infrastructure_check=True,new_screen_base_all_fresh=True,paired_task_endpoint_same_for_all_arms=True,local_TP4_remote_TP8_disclosed=True,development_not_independent_holdout=True,primary_comparison='ratio128 vs base; ratio128 vs prefill and prefill_mh128(alpha1.3) establish incremental effect.',input_schema_prefix='command string for ordinary actions; DIRECT full JSON during prior-public-state completion confirmation',normal_action_response_counter=True,MH_disabled_during_confirmation=True,pure_power_alpha=1.3,ratio_beta=1.3,goal_tool_remains_paused=True,current_user_authorized_scope='Two-machine idea debugging and bounded multi-task method verification; no full89 autopromotion in this controller.')
    for p in (ROOT/'power_agent').glob('*.py'):
        if p.read_bytes()!=(SOURCE/'power_agent'/p.name).read_bytes():raise RuntimeError('Source snapshot byte readback mismatch')
    write(MANIFEST,record);return record


async def trial(name):
    os.environ['LITELLM_LOCAL_MODEL_COST_MAP'] = 'True'
    sys.path[:0] = [str(SOURCE), str(ROOT), '/cpfs01/pnx/terminal-bench-2-1']
    from dotenv import load_dotenv
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for key in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'all_proxy'):
        os.environ.pop(key, None)
    from loguru import logger
    logger.remove()
    logger.disable('agentbay')
    from harbor.models.trial.config import TrialConfig
    from harbor.trial.trial import Trial
    from power_agent.tb21_completion_aware_round68 import CompletionAwareTB21Agent as TB21LocalSamplingAgent
    from scripts.shared_endpoint_actor_reservations import acquire, release
    manifest = json.loads(MANIFEST.read_text())
    row = next(r for r in manifest['rows'] if r['name'] == name)
    config = TrialConfig.model_validate_json(Path(row['configuration']).read_text())
    directory = Path(config.trials_dir) / name
    if directory.exists():
        raise RuntimeError('Preserve already attempted trial')
    public = SOURCE / 'task_public_inputs' / row['task']
    for filename in ('instruction.md', 'task.toml'):
        if (public / filename).read_bytes() != (TASKS / row['task'] / filename).read_bytes():
            raise RuntimeError('Public task settings changed after registration')
    claim = None
    while claim is None:
        claim = acquire(row['endpoint'], 1, name, 'tb21-round68-' + row['pool'])
        if claim is None:
            await asyncio.sleep(5)
    stats = dict(requests=0, responses=0, known_output_tokens=0, known_input_tokens=0,
                 valid_output_responses=0)
    outcome = dict(name=name, task=row['task'], arm=row['arm'], seed=row['seed'],
                   phase='admitted', started_at=stamp(), source=str(SOURCE))
    native = None
    started = time.monotonic()
    class BilledLLM(TB21LocalSamplingAgent.LLM_CLASS):
        def __init__(self, **kw):
            super().__init__(**kw)
            async def request(req):
                stats['requests'] += 1
                req.extensions['tb61_serial'] = stats['requests']
                body=json.loads(req.content)
                req.extensions['tb68_request_mode']='confirmation' if self.completion_confirmation_mode else 'ordinary'
                req.extensions['tb68_requested_output']=body.get('sampling_params',{}).get('max_new_tokens')
            async def response(resp):
                await resp.aread()
                stats['responses'] += 1
                try:
                    data = resp.json()
                    if isinstance(data, list) and len(data) == 1:
                        data = data[0]
                    usage = data.get('meta_info') or data.get('usage') or {}
                except (ValueError, AttributeError):
                    usage = {}
                output = usage.get('completion_tokens')
                if type(output) is int and output >= 0:
                    stats['known_output_tokens'] += output
                    stats['valid_output_responses'] += 1
                inputs = usage.get('prompt_tokens')
                if type(inputs) is int and inputs >= 0:
                    stats['known_input_tokens'] += inputs
                with (directory / 'physical-rpc.jsonl').open('a') as stream:
                    stream.write(json.dumps(dict(serial=resp.request.extensions.get('tb61_serial'),
                        path=resp.request.url.path, status=resp.status_code, usage=usage, input_mode=resp.request.extensions.get('tb68_request_mode'), requested_output=resp.request.extensions.get('tb68_requested_output'))) + '\n')
            self._client.event_hooks.setdefault('request', []).append(request)
            self._client.event_hooks.setdefault('response', []).append(response)
    TB21LocalSamplingAgent.LLM_CLASS = BilledLLM
    try:
        native = await Trial.create(config)
        write(directory / 'outcome.json', outcome)
        await native.run()
    except BaseException as error:
        outcome['driver_exception'] = dict(type=type(error).__name__, message=str(error)[:1500])
    finally:
        if native is not None:
            result = native.result
            actor = native.agent
            reward = result.verifier_result.rewards.get('reward') if result.verifier_result else None
            log = directory / 'trial.log'
            cleaned = log.is_file() and '[agentbay] session deleted' in log.read_text(errors='replace')
            complete = stats['requests'] == stats['responses'] == stats['valid_output_responses']
            charged = actor.returned_budget.used
            resource_path=directory/'resource-readback.jsonl'
            resources=[json.loads(line)for line in resource_path.read_text().splitlines()]if resource_path.exists()else[]
            resource_ok=len({v['container']for v in resources})>=3 and all(v['passed']for v in resources)
            outcome.update(actual_resources_verified=resource_ok, actual_resource_records=resources, endpoint=row['endpoint'], provider_USD=None, raw_reward=reward, observed_success=1 if reward == 1 else 0,
                original_exception=result.exception_info.model_dump(mode='json') if result.exception_info else None,
                cleanup_complete=cleaned, physical_RPC=stats, output_charge=charged,
                output_charge_verified=complete and charged == stats['known_output_tokens'],
                actor_metadata=result.agent_result.model_dump(mode='json') if result.agent_result else None,
                original_official_verifier=True, verifier_stdout_present=(directory / 'verifier/test-stdout.txt').is_file())
            if cleaned:
                release(claim['token'], 'original_task_terminal_and_cleaned')
        else:
            release(claim['token'], 'trial_creation_failed_before_actor')
            directory.mkdir(parents=True, exist_ok=True)
            outcome.update(observed_success=0, cleanup_complete=False, output_charge_verified=False)
        outcome.update(phase='terminal', finished_at=stamp(), seconds=time.monotonic()-started)
        write(directory / 'outcome.json', outcome)


def analyze(manifest):
    outcomes={}
    for row in manifest['rows']:
        p=Path(row['outcome'])
        if p.exists():
            d=json.loads(p.read_text())
            if d.get('phase')=='terminal':outcomes[row['name']]=d
    report=dict(at=stamp(),fixed_screen_tasks=len(manifest['tasks']),screen_cells=72,terminal=len(outcomes),qualification=[],arms={},paired_vs_base={},method_exceeds_base_confirmed=False)
    for row in manifest['rows']:
        if row['stage']=='qualification'and row['name']in outcomes:report['qualification'].append(outcomes[row['name']])
    screen=[row for row in manifest['rows']if row['stage']=='screen12']
    by={(row['task'],row['arm']):outcomes[row['name']]for row in screen if row['name']in outcomes}
    for arm in ARMS:
        records=[d for (task,a),d in by.items()if a==arm]
        report['arms'][arm]=dict(completed=len(records),successes=sum(d.get('raw_reward')==1 for d in records),unknown=sum(d.get('raw_reward')is None for d in records),known_output=sum(d.get('physical_RPC',{}).get('known_output_tokens',0)for d in records),all_charges_known=all(d.get('output_charge_verified')for d in records))
        if arm=='base':continue
        pairs=[(by[t,arm],by[t,'base'])for t in manifest['tasks']if(t,arm)in by and(t,'base')in by]
        evaluable=[(a,b)for a,b in pairs if a.get('raw_reward')in(0,1)and b.get('raw_reward')in(0,1)and a.get('actual_resources_verified')and b.get('actual_resources_verified')and a.get('output_charge_verified')and b.get('output_charge_verified')]
        report['paired_vs_base'][arm]=dict(completed_pairs=len(pairs),evaluable_pairs=len(evaluable),method_successes=sum(a['raw_reward']==1 for a,b in evaluable),base_successes=sum(b['raw_reward']==1 for a,b in evaluable),wins=sum(a['raw_reward']>b['raw_reward']for a,b in evaluable),losses=sum(a['raw_reward']<b['raw_reward']for a,b in evaluable),incomplete=len(evaluable)<len(manifest['tasks']))
    write(ROOT/'artifacts'/('tb21_two_machine_analysis_'+TAG+'.json'),report)
    return report


def schedule():
    if STATE.exists():raise RuntimeError('Preserve existing coordinator state')
    manifest=json.loads(MANIFEST.read_text());rows=manifest['rows'];children=[]
    qualification=[row for row in rows if row['stage']=='qualification']
    state=dict(pid=os.getpid(),phase='four_task_mechanical_qualification',started_at=stamp(),rows=rows)
    qualified=False
    while True:
        proofs=[]
        for host in ('local','remote145'):
            path=ROOT/'artifacts'/f'tb21_completion_native_{host}_round68_20261013.json'
            proofs.append(json.loads(path.read_text())if path.exists()else{})
        if not all(proof.get('phase')=='terminal'for proof in proofs):
            state['phase']='waiting_two_native_completion_proofs';write(STATE,state);time.sleep(15);continue
        if not all(proof.get('passed')for proof in proofs):
            state['phase']='native_completion_proof_failed';write(STATE,state);return
        for p,row in children:
            if p.poll()is not None:row.update(phase='driver_terminal',exit_code=p.returncode)
        if not qualified and all(row['phase']=='driver_terminal'for row in qualification):
            valid=[]
            for row in qualification:
                p=Path(row['outcome']);o=json.loads(p.read_text())if p.exists()else{}
                valid.append(o.get('actual_resources_verified')and o.get('output_charge_verified')and o.get('cleanup_complete')and o.get('raw_reward')in(0,1))
            if not all(valid):
                state['phase']='qualification_infrastructure_or_accounting_failure';write(STATE,state);analyze(manifest);return
            qualified=True;state['phase']='fixed12_six_arms_running'
        active=Counter((row['endpoint'],row['pool'])for p,row in children if p.poll()is None)
        for row in rows:
            if row['phase']!='registered'or(not qualified and row['stage']!='qualification'):continue
            key=(row['endpoint'],row['pool'])
            if active[key]>=4:continue
            log=ROOT/'logs'/(row['name']+'.log')
            with log.open('x')as stream:
                p=subprocess.Popen([PYTHON,str(SOURCE/'scripts'/Path(__file__).name),'--trial',row['name']],cwd=SOURCE,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            row.update(phase='driver_started',pid=p.pid,log=str(log));children.append((p,row));active[key]+=1
        state['updated_at']=stamp();write(STATE,state);analyze(manifest)
        if all(row['phase']=='driver_terminal'for row in rows):
            state['phase']='terminal_fixed12_six_arms';write(STATE,state);return
        time.sleep(15)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');parser.add_argument('--schedule',action='store_true');parser.add_argument('--trial');parser.add_argument('--analyze',action='store_true');args=parser.parse_args()
    if args.prepare:print(json.dumps(dict(cells=len(prepare()['rows']),launched=False)))
    elif args.schedule:schedule()
    elif args.trial:asyncio.run(trial(args.trial))
    elif args.analyze:print(json.dumps(analyze(json.loads(MANIFEST.read_text()))))
