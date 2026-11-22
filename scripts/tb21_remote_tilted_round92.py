"""Fresh full89 Qwen3.6 experience-tilted trials on a remote model endpoint."""
import argparse
import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import tomllib
import urllib.request
from urllib.parse import urlsplit

ROOT = Path('/cpfs01/pnx/power_agent')
sys.path.insert(0, str(ROOT))
from scripts.shared_endpoint_actor_reservations import process_live, acquire, release
from scripts.tb21_grounded_repair_round73 import write
from scripts.tb21_full80k_round84 import official_score_valid

TAG = 'remote_tilted_round92_20261014'
SOURCE = ROOT / 'artifacts' / ('tb21_source_' + TAG)
MANIFEST = ROOT / 'artifacts' / ('tb21_manifest_' + TAG + '.json')
QUEUE = ROOT / 'artifacts' / ('tb21_queue_' + TAG + '.json')
ANALYSIS = ROOT / 'artifacts' / ('tb21_analysis_' + TAG + '.json')
PROOF = ROOT / 'artifacts' / ('tb21_native_' + TAG + '.json')
PYTHON = '/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python'
TASKS = Path('/cpfs01/pnx/terminal-bench-2-1/tasks')
MODEL = 'Qwen/Qwen3.6-35B-A3B'
TOKENIZER = '/cpfs01/pnx/models/Qwen/Qwen3.6-35B-A3B'
CEILING = 1_000_000_000


def now():
    return datetime.now(timezone.utc).isoformat()


def prepare(api, api_key_env=None):
    assert urlsplit(api).hostname not in ('127.0.0.1', 'localhost', '109.22.116.225')
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text())
    previous = json.loads((ROOT / 'artifacts/v79_sampling_launch_20261007.json').read_text())
    prior_source = Path(previous['source_snapshot'])
    SOURCE.mkdir()
    shutil.copytree(prior_source / 'power_agent', SOURCE / 'power_agent', ignore=shutil.ignore_patterns('__pycache__'))
    scripts = SOURCE / 'scripts'
    scripts.mkdir()
    for name in ['tb21_remote_tilted_round92.py', 'tb21_registry_recovery_round63.py',
                 'tb21_classic_store_recovery_round89.py', 'shared_endpoint_actor_reservations.py']:
        shutil.copyfile(ROOT / 'scripts' / name, scripts / name)
    shutil.copyfile(prior_source / 'compiled_training_experience.json', SOURCE / 'compiled_training_experience.json')
    prior_driver = ROOT / 'artifacts/tb21_full80k_source_round84_20261013/scripts/tb21_two_machine_round68.py'
    driver = prior_driver.read_text()
    driver = driver.replace('    from power_agent.full_action_semantic_sampling_round84 import FullActionSemanticTB21Agent as TB21LocalSamplingAgent\n', '')
    anchor = '    config = TrialConfig.model_validate_json(Path(row[\'configuration\']).read_text())\n'
    assert driver.count(anchor) == 1
    driver = driver.replace(anchor, anchor + '    from harbor.utils.import_path import import_class\n    TB21LocalSamplingAgent = import_class(config.agent.import_path, label="agent")\n')
    driver = driver.replace('self.completion_confirmation_mode else', 'getattr(self, "completion_confirmation_mode", False) else')
    driver = driver.replace('            super().__init__(**kw)\n',
        '            super().__init__(**kw)\n            credential_env = manifest.get("remote_api_key_env")\n            if credential_env:\n                self._client.headers["Authorization"] = "Bearer " + os.environ[credential_env]\n')
    (scripts / 'remote_tilted_trial_driver.py').write_text(driver)
    old = next(c for c in previous['cells'] if c['arm'] == 'tilted')
    old_agent = json.loads(Path(old['config']).read_text())['agents'][0]
    local_manifest = json.loads((ROOT / 'artifacts/tb21_full80k_manifest_qwen35_round90_20261014.json').read_text())
    template = json.loads(Path(local_manifest['rows'][0]['configuration']).read_text())
    configs = ROOT / 'artifacts' / ('tb21_configs_' + TAG)
    configs.mkdir()
    trials = ROOT / 'artifacts' / ('tb21_trials_' + TAG)
    names = sorted(p.parent.name for p in TASKS.glob('*/task.toml'))
    assert len(names) == 89
    rows = []
    for task, stage, seed in [('openssl-selfsigned-cert', 'qualification', 2026109200)] + [(t, 'full89', 2026106101) for t in names]:
        name = f'tb21-tilted-{task}-remote-seed{seed}-{TAG}'
        task_spec = tomllib.loads((TASKS / task / 'task.toml').read_text())
        timeout = task_spec['agent']['timeout_sec']
        config = json.loads(json.dumps(template))
        config.update(task=dict(path=str(TASKS / task)), trial_name=name, trials_dir=str(trials))
        config['agent'].update(name='remote-experience-tilted-round92',
            import_path='power_agent.experience_sampling_ablation:ExperienceSamplingAblation',
            model_name='openai/' + MODEL, override_timeout_sec=None, concurrency_group=name)
        kwargs = json.loads(json.dumps(old_agent['kwargs']))
        kwargs.update(sampling_arm='tilted', api_base=api, sampling_seed=seed,
            experience_index_path=str(SOURCE / 'compiled_training_experience.json'),
            fixed_alpha=1.5, experience_beta=.5, experience_use_guide=True,
            block_size=80000, total_token_limit=CEILING, max_turns=1_000_000,
            sampling_budget_sec=timeout, sampling_boundary_reserve_sec=min(90, timeout / 10),
            proposal_token_multiplier=None, proposal_token_limit=None,
            proposal_timeout_sec=None, proposal_budget_fraction=.3)
        kwargs['llm_kwargs'].update(max_tokens=80000, max_input_tokens=262144,
            tokenizer_path=TOKENIZER, request_timeout_sec=timeout)
        config['agent']['kwargs'] = kwargs
        path = configs / (name + '.json')
        write(path, config)
        public = SOURCE / 'task_public_inputs' / task
        public.mkdir(parents=True, exist_ok=True)
        for file in ['instruction.md', 'task.toml']:
            shutil.copyfile(TASKS / task / file, public / file)
        rows.append(dict(name=name, task=task, arm='tilted', seed=seed, stage=stage,
            endpoint=api, pool='full', configuration=str(path), outcome=str(trials / name / 'outcome.json'), phase='registered'))
    record = dict(registered_at=now(), tasks=names, rows=rows, model=MODEL,
        endpoint=api, remote_api_key_env=api_key_env, source_snapshot=str(SOURCE),
        prior_source_snapshot=str(prior_source), formal_trials=89, mechanical_qualifications=1,
        per_arm_concurrency=4, reply_cap=80000, token_stage_size=80000,
        target='p_original^1.0 * p_frozen_training_memory^0.5',
        proposal='p_frozen_training_memory at temperature 1', alpha=1.5, beta=.5,
        MH_steps_per_token_stage=2, cut_law='uniform_over_restorable_policy_tokens',
        correction='actual proposal log probabilities and forward/reverse cut probabilities',
        proposal_time_fraction=.3, proposal_output_cap=None,
        initial_and_incumbent_growth_use_memory_context=True,
        original_task_resources_and_timeouts=True, old_results_reused=False,
        local_qwen35_experiment_modified=False, hidden_verifier_online=False,
        protocol_changes_from_pilot=['80000 reply and token stage; old 16384/2048 caps removed',
            'original task timeouts instead of a common7200', 'nonbinding cumulative token and turn ceilings',
            'remove32768 proposal output ceiling and180s proposal timeout',
            'same verified classic-store environment and explicit session release as current local run'],
        frozen_method_source_unchanged=all((SOURCE / 'power_agent' / f).read_bytes() == (prior_source / 'power_agent' / f).read_bytes()
            for f in ['experience_sampling_ablation.py', 'experience_token_power.py', 'factorial_artifact_mcmc_power.py']))
    write(MANIFEST, record)
    return record


def analyze():
    manifest = json.loads(MANIFEST.read_text())
    terminal = []
    pending = []
    for r in manifest['rows']:
        if r['stage'] != 'full89':
            continue
        path = Path(r['outcome'])
        d = json.loads(path.read_text()) if path.exists() else {}
        if d.get('phase') == 'terminal':
            terminal.append(d)
        else:
            pending.append(r['task'])
    graded = [d for d in terminal if official_score_valid(d)]
    closed = [d for d in graded if d.get('output_charge_verified')]
    report = dict(at=now(), model=MODEL, arm='tilted', task_count=89,
        attempted_terminal=len(terminal), officially_scored=len(graded), successes=sum(d['raw_reward']==1 for d in graded),
        complete89_scores=len(graded)==89, cost_complete_scored=len(closed),
        known_output_tokens=sum((d.get('physical_RPC')or{}).get('known_output_tokens',0) for d in terminal),
        known_input_tokens=sum((d.get('physical_RPC')or{}).get('known_input_tokens',0) for d in terminal),
        pending_tasks=pending, unscored=[dict(task=d['task'], exception=d.get('original_exception')) for d in terminal if not official_score_valid(d)],
        matched_base_in_this_remote_experiment=False, local_model_differs=True,
        no_cross_model_performance_claim=True)
    write(ANALYSIS, report)
    return report


async def trial(name):
    sys.path[:0] = [str(SOURCE), str(ROOT), '/cpfs01/pnx/terminal-bench-2-1']
    from scripts import remote_tilted_trial_driver as driver
    driver.SOURCE = SOURCE
    driver.MANIFEST = MANIFEST
    await driver.trial(name)


async def probe():
    sys.path[:0] = [str(SOURCE), str(ROOT), '/cpfs01/pnx/terminal-bench-2-1']
    from dotenv import load_dotenv
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy'):
        os.environ.pop(key, None)
    write(PROOF, dict(phase='waiting_remote_endpoint', pid=os.getpid(), model=MODEL, model_calls=0))
    manifest = json.loads(MANIFEST.read_text())
    while True:
        manifest = json.loads(MANIFEST.read_text())
        api = manifest['endpoint']
        headers = {}
        credential_env = manifest.get('remote_api_key_env')
        if credential_env:
            headers['Authorization'] = 'Bearer ' + os.environ[credential_env]
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            models = json.load(opener.open(urllib.request.Request(api.rstrip('/')+'/models', headers=headers), timeout=5))
            ids = [v['id'].removeprefix('openai/') for v in models['data']]
            if MODEL not in ids:
                raise RuntimeError('Remote model does not match Qwen3.6')
            break
        except (OSError, ValueError, RuntimeError) as error:
            write(PROOF, dict(phase='waiting_remote_endpoint', pid=os.getpid(), at=now(), endpoint=api,
                model=MODEL, model_calls=0, error=type(error).__name__+': '+str(error)[:200]))
            await asyncio.sleep(45)
    claim = None
    while claim is None:
        claim = acquire(api, 1, TAG+'-native-probe', 'native-remote-tilted')
        if claim is None:
            await asyncio.sleep(5)
    from power_agent.experience_sampling_ablation import SamplingComputeLLM
    from power_agent.diagnostic_experience_power import ReturnedTokenBudget
    model = SamplingComputeLLM(model_name=MODEL, api_base=api, tokenizer_path=TOKENIZER,
        alpha=1.5, proposal_temperature=1., mcmc_steps=0, block_count=1,
        max_tokens=80000, max_input_tokens=262144, request_timeout_sec=600.)
    if credential_env:
        model._client.headers.update(headers)
    guide = '\n<terminal_experience>For missing output directories, check the path and create the required parent directory.</terminal_experience>\n'
    model.configure_experience(guide, 1.5, .5)
    model.sampling_compute = {}
    model.returned_budget = ReturnedTokenBudget(CEILING)
    requests = []
    metas = []
    async def request(req):
        requests.append(json.loads(req.content))
    async def response(resp):
        await resp.aread()
        metas.append(resp.json()['meta_info'])
    model._client.event_hooks['request'] = [request]
    model._client.event_hooks['response'] = [response]
    try:
        result = await model.continue_action_response(prompt='Return action JSON with commands=[] and task_complete=false.'+guide,
            message_history=[], prefix_token_ids=[], prefix_proposal_logprobs=[], prefix_base_logprobs=[],
            prefix_target_logprobs=[], max_new_tokens=80000, sampling_temperature=1., seed=2026109201)
        scores = result.extra['experience_scores']
        p0, pm = scores['new_original_logprobs'], scores['new_memory_logprobs']
        target = result.extra['target_logprobs']
        checks = dict(generation_allows80000=requests[0]['sampling_params']['max_new_tokens']==80000,
            target_alignment=len(target)==len(result.completion_token_ids)==len(p0)==len(pm),
            tilted_target_correct=all(abs(t-(a+.5*b))<1e-10 for t,a,b in zip(target,p0,pm,strict=True)),
            original_context_rescored=scores['original_score_requested'],
            actual_memory_T1_probability=scores['memory_score_source']=='actual_T1_decode_probability',
            all_returned_output_charged=model.returned_budget.used==sum(m['completion_tokens'] for m in metas),
            all_inputs_accounted=result.usage.prompt_tokens==sum(m['prompt_tokens'] for m in metas))
        write(PROOF, dict(phase='terminal', passed=all(checks.values()), pid=os.getpid(), at=now(), endpoint=api,
            model=MODEL, checks=checks, model_calls=len(requests), physical_output=model.returned_budget.used,
            scope='Native target alignment and accounting only; no task performance claim.'))
    except BaseException as error:
        write(PROOF, dict(phase='terminal', passed=False, pid=os.getpid(), error=type(error).__name__+': '+str(error)[:500]))
        raise
    finally:
        await model._client.aclose()
        release(claim['token'], 'remote_tilted_native_probe_complete')


def schedule(resume=False):
    manifest = json.loads(MANIFEST.read_text())
    if QUEUE.exists() and not resume:
        raise RuntimeError('Existing remote queue must be preserved')
    rows = json.loads(QUEUE.read_text())['rows'] if resume else manifest['rows']
    state = dict(pid=os.getpid(), phase='waiting_remote_endpoint', rows=rows)
    while True:
        for r in rows:
            if r['phase']=='driver_started' and not process_live(r['pid']):
                r['phase']='driver_terminal'
        proof = json.loads(PROOF.read_text()) if PROOF.exists() else {}
        if proof.get('phase')=='terminal' and not proof.get('passed'):
            state['phase']='native_protocol_failed'
            write(QUEUE,state)
            return
        qualifiers = [r for r in rows if r['stage']=='qualification']
        finished = [r for r in qualifiers if r['phase']=='driver_terminal']
        checks = [json.loads(Path(r['outcome']).read_text()) for r in finished]
        if any(not (d.get('raw_reward') in (0,1) and all(d.get(k) for k in
            ['actual_resources_verified','output_charge_verified','cleanup_complete'])) for d in checks):
            state['phase']='qualification_infrastructure_failure'
            write(QUEUE,state)
            return
        ready = len(finished)==len(qualifiers)
        state['phase']='full89_tilted_running' if ready else 'qualification_running' if proof.get('passed') else 'waiting_remote_endpoint'
        active = sum(r['phase']=='driver_started' for r in rows)
        if proof.get('passed'):
            for r in rows:
                if r['phase']!='registered' or active>=4 or (not ready and r['stage']!='qualification'):
                    continue
                log=ROOT/'logs'/(r['name']+'.log')
                with log.open('x') as stream:
                    process=subprocess.Popen([PYTHON,str(SOURCE/'scripts/tb21_remote_tilted_round92.py'),'--trial',r['name']],
                        cwd=SOURCE,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                r.update(phase='driver_started',pid=process.pid,log=str(log))
                active+=1
        state.update(updated_at=now(), endpoint=manifest['endpoint'], native_phase=proof.get('phase'))
        write(QUEUE,state)
        result=analyze()
        if all(r['phase']=='driver_terminal' for r in rows):
            state['phase']='terminal_full89_scored' if result['complete89_scores'] else 'terminal_with_missing_scores'
            write(QUEUE,state)
            return
        time.sleep(15)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--api',default='http://109.22.128.145:18600/v1')
    parser.add_argument('--api-key-env')
    parser.add_argument('--probe',action='store_true')
    parser.add_argument('--schedule',action='store_true')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--trial')
    args=parser.parse_args()
    if args.prepare:
        m=prepare(args.api,args.api_key_env)
        print(json.dumps(dict(formal_trials=m['formal_trials'],reply_cap=m['reply_cap'],model=m['model'],arm='tilted',endpoint=m['endpoint'])))
    elif args.probe:
        asyncio.run(probe())
    elif args.schedule or args.resume:
        schedule(args.resume)
    elif args.trial:
        asyncio.run(trial(args.trial))


if __name__=='__main__':
    main()
