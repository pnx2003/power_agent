"""Wait for node164, then run only the frozen TB2.1 main method on Qwen3.6."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import sys
import threading
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.queue_skills_tuning_round416 import read, write, environment

RUN = ROOT / 'artifacts/qwen36_tb21_main_round443_20261031'
REFERENCE = ROOT / 'artifacts/main_ablation_round404_20261027/local/campaign/terminal_source'
SOURCE = RUN / 'terminal_source'
ENDPOINT = 'http://109.22.128.164:8000'
MODEL = 'Qwen/Qwen3.6-35B-A3B'
TOKENIZER = '/cpfs01/pnx/models/' + MODEL
FOLDER = RUN / 'jobs/terminalbench_main_tb404_s111'
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def prepare():
    if (RUN / 'registration.json').exists():
        return read(RUN / 'registration.json')
    RUN.mkdir(parents=True, exist_ok=True)
    shutil.copytree(REFERENCE, SOURCE, ignore=shutil.ignore_patterns('__pycache__'), dirs_exist_ok=True)
    for package in ['power_agent', 'scripts']:
        for path in (SOURCE / package).glob('*.py'):
            content = path.read_text().replace('Qwen3.5-35B-A3B', 'Qwen3.6-35B-A3B')
            content = content.replace('/cpfs01/models/Qwen/Qwen3.6-35B-A3B', TOKENIZER)
            content = content.replace('sys.path.insert(0,str(ROOT))',
                'sys.path.insert(0,str(Path(__file__).resolve().parents[1]))')
            content = content.replace('sys.path.insert(0, str(ROOT))',
                'sys.path.insert(0, str(Path(__file__).resolve().parents[1]))')
            path.write_text(content)
    templates = read(SOURCE / 'templates.json')
    for template in templates.values():
        template['agent']['model_name'] = 'openai/' + MODEL
        template['agent']['kwargs']['llm_kwargs']['tokenizer_path'] = TOKENIZER
    write(SOURCE / 'templates.json', templates)
    cap_path = RUN / 'endpoint_capacity.json'
    write(cap_path, dict(endpoint_caps={'109.22.128.164:8000': 12}))
    registry = SOURCE / 'scripts/shared_endpoint_actor_reservations.py'
    text = registry.read_text()
    start = text.index('CAP_CONFIG=')
    end = text.index('\n', start)
    registry.write_text(text[:start] + f'CAP_CONFIG=Path({str(cap_path)!r})' + text[end:])
    job = dict(id=FOLDER.name, policy='main_tb404', seed=111, tasks=sorted(templates),
        benchmark='terminalbench', source_snapshot=str(SOURCE),
        agent_import_path='power_agent.tb21_progress_sampling_round355:ProgressSamplingAgent',
        native_request_slot_admission=True, live_trial_limit=12,
        per_backend_live_trial_limit=12, attempt_limit=3)
    write(FOLDER / 'job.json', job)
    registration = dict(at=time.time(), endpoint=ENDPOINT, model=MODEL, tokenizer=TOKENIZER,
        job=job, source_reference=str(REFERENCE), base_rerun=False, other_arms=[],
        protocol='Frozen main_tb404 / typed_adaptive_stall; original89 tasks, timeouts and verifier; reply80000/context262144 unchanged.',
        baseline='Existing user base retained; baseline protocol/seed must be checked before reporting paired accuracy.',
        resource_plan='12 live trials and at most12 native inference requests on node164; existing eight-node pool unchanged.',
        selection='First valid outcome including zero; retry only infrastructure-invalid trials, up to3 attempts.',
        key_ids=['9a2e2d', '94825e', 'f16e72', '600b0c', '580916', '798cc7'])
    write(RUN / 'registration.json', registration)
    return registration


def model_ready(endpoint=ENDPOINT):
    with OPENER.open(endpoint + '/health', timeout=5) as response:
        if response.status != 200:
            raise ValueError('Model health check failed')
    with OPENER.open(endpoint + '/model_info', timeout=5) as response:
        info = json.load(response)
    if Path(info.get('model_path', '')).name != MODEL.split('/')[-1]:
        raise ValueError('Endpoint is not yet serving the registered Qwen3.6 checkpoint')
    expected_tp = read(RUN / 'registration.json').get('expected_tp_size')
    metadata = dict(endpoint=endpoint, model_path=info['model_path'])
    if expected_tp is not None:
        with OPENER.open(endpoint + '/server_info', timeout=5) as response:
            server = json.load(response)
        args = server.get('server_args', server)
        if args.get('tp_size') != expected_tp:
            raise ValueError(f'Waiting for TP={expected_tp}; current TP={args.get("tp_size")}')
        metadata['tp_size'] = args['tp_size']
    return metadata


def preflight(endpoint=ENDPOINT):
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(Path(TOKENIZER) / 'tokenizer.json'))
    payload = dict(input_ids=tokenizer.encode('Hello').ids,
        sampling_params=dict(max_new_tokens=2, temperature=.6, top_p=.95, top_k=20,
                             presence_penalty=0., sampling_seed=111),
        return_logprob=True, return_text_in_logprobs=False, top_logprobs_num=0)
    request = urllib.request.Request(endpoint + '/generate',
        data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
    with OPENER.open(request, timeout=60) as response:
        result = json.load(response)
    meta = result['meta_info']
    if not meta.get('output_token_logprobs'):
        raise ValueError('Native generation/logprob interface not ready')
    name = 'preflight.json' if endpoint == ENDPOINT else 'preflight141.json'
    write(RUN / name, dict(at=time.time(), endpoint=endpoint,
        successful=True, completion_tokens=meta.get('completion_tokens'),
        native_generation_and_output_logprobs=True, benchmark_result=False))


def watch_backends():
    checked = set()
    while True:
        registration = read(RUN / 'registration.json')
        ready, states = [], []
        for endpoint in registration.get('endpoints', [ENDPOINT]):
            try:
                metadata = model_ready(endpoint)
                if endpoint not in checked:
                    preflight(endpoint)
                    checked.add(endpoint)
                ready.append(endpoint)
                states.append(dict(metadata, ready=True))
            except (OSError, ValueError) as error:
                checked.discard(endpoint)
                states.append(dict(endpoint=endpoint, ready=False, error=str(error)))
        write(RUN / 'backends.json', dict(at=time.time(), ready=ready, states=states))
        time.sleep(15)


def run():
    registration = prepare()
    with (RUN / 'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            metadata = None
            errors = []
            for endpoint in registration.get('endpoints', [ENDPOINT]):
                try:
                    metadata = model_ready(endpoint)
                    preflight(endpoint)
                    break
                except (OSError, ValueError) as error:
                    metadata = None
                    errors.append(dict(endpoint=endpoint, error=str(error)))
            if metadata is not None:
                break
            write(RUN / 'status.json', dict(at=time.time(), pid=os.getpid(),
                phase='waiting_for_model', endpoint=ENDPOINT, planned=89,
                errors=errors, base_rerun=False))
            time.sleep(15)
        write(RUN / 'backend_metadata.json', metadata)
        write(RUN / 'backends.json', dict(at=time.time(), ready=[metadata['endpoint']]))
        threading.Thread(target=watch_backends, daemon=True).start()
        write(RUN / 'status.json', dict(at=time.time(), pid=os.getpid(), phase='running',
            endpoint=ENDPOINT, planned=89, base_rerun=False))
        from scripts import run_terminal_research_round335 as runner
        runner.campaign.D = RUN
        runner.ready_states = lambda: read(RUN / 'backends.json').get('ready', [])
        env = environment()
        env.update(RESEARCH_BACKGROUND_JOB='1',
            AGENTBAY_KEY_IDS=','.join(registration['key_ids']), AGENTBAY_KEY_SOFT_CAP='64')
        result = runner.run_job(FOLDER, registration['job'], env, {})
        write(RUN / 'status.json', dict(at=time.time(), pid=os.getpid(), endpoint=ENDPOINT,
            base_rerun=False, **result))


if __name__ == '__main__':
    if '--prepare' in sys.argv:
        print(json.dumps(prepare(), ensure_ascii=False))
    else:
        run()
