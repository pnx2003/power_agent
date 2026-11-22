"""Fresh method-only ClawArena evaluation with the corrected history adapter."""
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import httpx
import yaml
from clawarena_team.scoring.report import (
    build_run_report, collect_scenario_metadata, paper_composite_from_legacy,
)

ROOT = Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(ROOT))
from power_agent.clawarena_costs_round328 import physical_costs
OLD = ROOT/'artifacts/clawarena_team_paired_round314_20261019'
D = ROOT/'artifacts/clawarena_team_method_round325_20261021'
PYTHON = ROOT/'artifacts/clawarena_team_env_round305/bin/python'
DATA = ROOT/'third_party/ClawArena/ClawArena-Team/data/clawarena-team'
PORT = 18726
ARM = 'thought05'


def now():
    return datetime.now(timezone.utc).isoformat()


def write(name, value):
    path = D/name
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    temporary.replace(path)


def records(name):
    path = D/name
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def prepare():
    if (D/'launch.json').exists():
        raise RuntimeError('Preserve the existing method-only run; it is already launched')
    D.mkdir(exist_ok=True)
    inventory = json.loads((OLD/'inventory.json').read_text())
    write('inventory.json', inventory)
    eligible = [r['scenario_id'] for r in inventory if r['status']=='queued']
    planned_rounds = sum(r['rounds'] for r in inventory if r['status']=='queued')
    skills = Path(json.loads((ROOT/'artifacts/skillsbench_current_run.json').read_text())['directory'])
    write('scope.json', dict(at=now(), adapter_revision='clawarena-round324',
        evaluation='method_only', arm=ARM, scenarios=eligible, planned_scenarios=len(eligible),
        planned_rounds=planned_rounds, predecessor=str(skills),
        historical_results_reused=False, baseline_jobs=0, previous_run_preserved=str(OLD),
        method=dict(manager='hybrid_thought05', thinking_boundary=8192,
            recovery_temperature=1., recovery_presence_penalty=.5,
            after_thinking=dict(temperature=.6, top_p=.95, top_k=20, presence_penalty=0.)),
        workers='Fixed T0.6, as in the existing manager-only experiment',
        repairs=['Restore native reasoning history for manager and workers',
                 'Report logical reply usage while retaining physical request costs',
                 'Record adapter revision for every history-normalization request'],
        official_harness_tasks_verifiers_limits_unchanged=True,
        per_backend_concurrency=8, scenario_concurrency=12,
        blocked_scenarios=[r for r in inventory if r['status']=='blocked']))
    config = yaml.safe_load((OLD/ARM/'config.yaml').read_text())
    for key in ('llm', 'vlm'):
        config['model_pool'][key]['api_base'] = f'http://127.0.0.1:{PORT}/{ARM}/pool/v1'
    config['paths']['concurrency'] = 12
    folder = D/ARM
    folder.mkdir(exist_ok=True)
    (folder/'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
    model = json.loads((OLD/ARM/'main_model.json').read_text())
    model['main']['api_base'] = f'http://127.0.0.1:{PORT}/{ARM}/main/v1'
    write(ARM+'/main_model.json', model)
    for directory, names in {
        'scripts':['run_clawarena_method_round325.py','clawarena_paired_proxy_round314.py',
                   'skillsbench_official_gateway_round310.py','clawarena_paired_proxy_round307.py'],
        'power_agent':['clawarena_history_round324.py','clawarena_feedback_signal_round309.py',
                       'screen_feedback_signal_round167.py','responses_compat_round310.py'],
        'tests':['test_clawarena_harness_round324.py'],
    }.items():
        for name in names:
            target = D/'source'/name
            target.parent.mkdir(exist_ok=True)
            shutil.copyfile(ROOT/directory/name, target)
    return skills, eligible, planned_rounds


def analyze(child, eligible, planned_rounds, phase):
    rows, info = collect_scenario_metadata([D/ARM/'runs'])
    if rows:
        report, markdown = build_run_report('clawarena-method-round325', rows)
        write('report.json', report)
        (D/'report.md').write_text(markdown)
        sms = paper_composite_from_legacy(report['composite'])['SMS']
    else:
        sms = None
    physical = [r for r in records('physical_calls.jsonl') if r['arm']==ARM]
    normalization = [r for r in records('clawarena_history_normalization.jsonl')
                     if r['arm']==ARM]
    stages = [r for r in records('sampling_stages.jsonl') if r['arm']==ARM and r.get('scenario') in eligible]
    completed = {r['scenario_id'] for r in rows}
    write('progress.json', dict(at=now(), controller_pid=os.getpid(), phase=phase,
        adapter_revision='clawarena-round324', evaluation='method_only', baseline_jobs=0,
        planned_scenarios=len(eligible), planned_rounds=planned_rounds,
        completed_scenarios=len(rows), evaluated_rounds=sum(len(r['rounds']) for r in rows),
        passed_rounds=sum(bool(q['passed']) for r in rows for q in r['rounds']), paper_sms=sms,
        pending_scenarios=[sid for sid in eligible if sid not in completed],
        child_pid=child.pid if child else None, exit_code=child.poll() if child else None,
        restored_history_turns=sum(r['restored_assistant_turns'] for r in normalization),
        recovery_replies=sum(bool(r['recovery']) for r in stages),
        physical_costs=physical_costs(physical),
        metadata_sources=info['sources'], incomplete_not_counted_as_zero=True))
    return completed


def preflight():
    tools = [dict(type='function', function=dict(name='Read', description='Read a file.',
        parameters=dict(type='object', properties=dict(file_path=dict(type='string')),
                        required=['file_path'])))]
    checks = []
    with httpx.Client(trust_env=False, timeout=120) as client:
        for role in ('main', 'pool'):
            messages = [dict(role='user', content='Use Read to read /workspace/preflight.txt. '
                'Make the tool call now. After the tool returns, just reply OK.')]
            url = f'http://127.0.0.1:{PORT}/{ARM}/{role}/v1/chat/completions'
            response = client.post(url, json=dict(model='Qwen/Qwen3.5-35B-A3B',
                messages=messages, tools=tools, max_completion_tokens=1200))
            response.raise_for_status()
            message = response.json()['choices'][0]['message']
            assert message.get('tool_calls') and message.get('reasoning_content'), (role, message)
            # Match the official provider: it retains visible text and calls,
            # but omits reasoning_content on the next turn.
            previous = copy.deepcopy(message)
            previous.pop('reasoning_content', None)
            messages.append(previous)
            messages.extend(dict(role='tool', tool_call_id=call['id'],
                content='file not found: /workspace/preflight.txt' if role=='main' else 'preflight data')
                for call in message['tool_calls'])
            response = client.post(url, json=dict(model='Qwen/Qwen3.5-35B-A3B',
                messages=messages, tools=tools, max_completion_tokens=1200))
            response.raise_for_status()
            normalization = records('clawarena_history_normalization.jsonl')[-1]
            assert normalization['role']==role and normalization['restored_assistant_turns']==1
            if role=='main':
                stage = records('sampling_stages.jsonl')[-1]
                assert stage['recovery'] and stage['stages'][0]['phase']=='recovery_thought'
                assert stage['stages'][0]['parameters']['presence_penalty']==.5
            checks.append(dict(role=role, restored_assistant_turns=1, passed=True))
    write('preflight/result.json', dict(at=now(), passed=True, checks=checks))
    # Keep protocol checks separate from benchmark requests and costs.
    for name in ['physical_calls.jsonl','sampling_stages.jsonl','clawarena_history_normalization.jsonl',
                 'clawarena_reasoning_history.jsonl']:
        if (D/name).exists():
            (D/name).replace(D/'preflight'/name)


def predecessor_ready(skills):
    rows = json.loads((skills/'manifest.json').read_text())['rows']
    counts = {phase:sum(r['phase']==phase for r in rows) for phase in {r['phase'] for r in rows}}
    controller = json.loads((skills/'retry_controller_round315.json').read_text())
    ready = ((skills/'admission_finished_retry_round315.json').exists()
        and not (skills/'repair_followthrough_active_round320.json').exists()
        and controller.get('phase')=='finished'
        and not any(r['phase']=='running' for r in rows))
    if ready:
        try:
            health = httpx.get('http://127.0.0.1:18814/health', trust_env=False, timeout=5).json()
            ready = not any(health['active'].values())
        except httpx.ConnectError:
            pass
    return ready, counts


def main():
    skills, eligible, planned_rounds = prepare()
    analyze(None, eligible, planned_rounds, 'queued')
    env = dict(os.environ, CLAW_PAIRED_DEST=str(D), CLAW_GATEWAY_PORT=str(PORT),
        CLAW_CONCURRENCY_PER_ARM='24', CATEAM_PROVIDER_TIMEOUT_SEC='1200',
        NO_PROXY='127.0.0.1,localhost',
        SKILLSBENCH_READINESS_FILES=','.join(str(p) for p in skills.glob('backend_readiness*.json')))
    for key in ('http_proxy','https_proxy','all_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY',
                'SKILLSBENCH_BACKEND_ALLOWLIST','SKILLSBENCH_FALLBACK_GATEWAY'):
        env.pop(key, None)
    launch = dict(at=now(), controller_pid=os.getpid(), evaluation='method_only', predecessor=str(skills))
    write('launch.json', launch)
    pointer = dict(launch, directory=str(D))
    (ROOT/'artifacts/clawarena_current_run.json').write_text(json.dumps(pointer, indent=2)+'\n')
    gateway = child = None
    try:
        while True:
            ready, counts = predecessor_ready(skills)
            if ready:
                break
            write('queue.json', dict(at=now(), phase='waiting_for_skillsbench',
                controller_pid=os.getpid(), predecessor=str(skills), predecessor_counts=counts,
                planned_scenarios=len(eligible), planned_rounds=planned_rounds, baseline_jobs=0))
            time.sleep(30)
        write('queue.json', dict(at=now(), phase='preflight', controller_pid=os.getpid()))
        with (D/'gateway.log').open('a') as log:
            gateway = subprocess.Popen([str(PYTHON),str(ROOT/'scripts/clawarena_paired_proxy_round314.py')],
                cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        for _ in range(120):
            if gateway.poll() is not None:
                raise RuntimeError('Corrected ClawArena gateway exited')
            try:
                health = httpx.get(f'http://127.0.0.1:{PORT}/health', trust_env=False, timeout=2).json()
                if health.get('adapter_revision')=='clawarena-round324':
                    break
            except httpx.ConnectError:
                pass
            time.sleep(.5)
        else:
            raise RuntimeError('Corrected ClawArena gateway did not start')
        preflight()
        pending = list(eligible)
        for wave in range(3):
            command = [str(PYTHON.parent/'clawarena-team'),'run','-d',str(DATA),'-t',','.join(pending),
                '--config',str(D/ARM/'config.yaml'),'-m',(D/ARM/'main_model.json').read_text(),
                '-c','12','-o',str(D/ARM/'runs')]
            with (D/ARM/'run.log').open('a') as log:
                child = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                    stdout=log, stderr=subprocess.STDOUT)
            launch.update(gateway_pid=gateway.pid, child_pid=child.pid, wave=wave,
                          started_at=now(), command=command)
            write('launch.json', launch)
            write('queue.json', dict(at=now(), phase='running', child_pid=child.pid, wave=wave))
            while child.poll() is None:
                if gateway.poll() is not None:
                    raise RuntimeError('ClawArena gateway exited during evaluation')
                analyze(child, eligible, planned_rounds, 'running')
                time.sleep(30)
            completed = analyze(child, eligible, planned_rounds, 'collecting')
            pending = [sid for sid in eligible if sid not in completed]
            if not pending:
                break
        phase = 'finished' if not pending else 'needs_attention'
        analyze(child, eligible, planned_rounds, phase)
        write('terminal.json', dict(at=now(), phase=phase, exit_code=child.returncode,
            completed_scenarios=len(eligible)-len(pending), pending_scenarios=pending))
        write('queue.json', dict(at=now(), phase=phase, pending_scenarios=pending))
    except Exception as exc:
        write('terminal.json', dict(at=now(), phase='failed', error=str(exc)))
        write('queue.json', dict(at=now(), phase='failed', error=str(exc)))
        raise
    finally:
        if child and child.poll() is None:
            child.terminate()
            child.wait(timeout=30)
        if gateway:
            gateway.terminate()
            gateway.wait(timeout=30)


if __name__ == '__main__':
    main()
