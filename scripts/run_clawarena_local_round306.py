"""Run official ClawArena-Team scenarios supported by the existing local pool."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = Path('/cpfs01/pnx/power_agent')
DEST = ROOT / 'artifacts/clawarena_team_local_round306_20261019'
DATA = ROOT / 'third_party/ClawArena/ClawArena-Team/data/clawarena-team'
PYTHON = ROOT / 'artifacts/clawarena_team_env_round305/bin/python'
CLI = PYTHON.parent / 'clawarena-team'

def utc():
    return datetime.now(timezone.utc).isoformat()

def save(name, value):
    target = DEST / name
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(target)

def progress(child=None):
    from clawarena_team.scoring.report import collect_scenario_metadata, build_run_report
    rows, info = collect_scenario_metadata([DEST / 'runs'])
    report, markdown = build_run_report('clawarena-local-round306', rows)
    save('report.json', report)
    (DEST / 'report.md').write_text(markdown)
    calls = []
    journal = DEST / 'physical_calls.jsonl'
    if journal.exists():
        for line in journal.read_text().splitlines():
            try:
                calls.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    save('progress.json', dict(updated_at=utc(), controller_pid=os.getpid(),
         child_pid=child.pid if child else None, child_exit_code=child.poll() if child else None,
         completed_scenarios=len(rows), evaluated_rounds=sum(len(r.get('rounds', [])) for r in rows),
         passed_rounds=sum(bool(x.get('passed')) for r in rows for x in r.get('rounds', [])),
         physical_requests=len(calls), input_tokens=sum((c.get('usage') or {}).get('prompt_tokens', 0) for c in calls),
         output_tokens=sum((c.get('usage') or {}).get('completion_tokens', 0) for c in calls),
         official_report=str(DEST / 'report.json'), metadata_sources=info))


def main():
    import yaml
    from clawarena_team.runner.dataset import load_dataset
    from clawarena_team.runner.validator import validate_dataset_strict
    DEST.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    for name in ('http_proxy', 'https_proxy', 'all_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY'):
        env.pop(name, None)
    env['NO_PROXY'] = '127.0.0.1,localhost'
    env['CATEAM_PROVIDER_TIMEOUT_SEC'] = '1200'
    tests, manifests, scenarios = load_dataset(DATA)
    validation = validate_dataset_strict(DATA)
    save('dataset_validation.json', dict(errors=validation.errors, warnings=validation.warnings))
    inventory = []
    eligible = []
    for sid, scenario in scenarios.items():
        folder = manifests.scenarios[sid].parent
        audio = [str(p.relative_to(folder)) for p in folder.rglob('*')
                 if p.is_file() and p.suffix.lower() in ('.wav', '.mp3', '.flac', '.m4a', '.ogg', '.aac')]
        errors = [e for e in validation.errors if sid in e]
        reason = 'dataset_error' if errors else 'audio_pool_unavailable' if audio else None
        inventory.append(dict(scenario_id=sid, rounds=len(scenario.rounds), audio_files=audio,
                              status='blocked' if reason else 'queued', blocking_reason=reason, dataset_errors=errors))
        if reason is None:
            eligible.append(sid)
    save('inventory.json', inventory)
    save('scope.json', dict(created_at=utc(), official_harness=True, official_data=True, official_verifiers=True,
         official_code_modified=False, model='Qwen/Qwen3.5-35B-A3B', temperature=0.6,
         reply_max_tokens=24000, context_limits=dict(main=200000, subagent=100000),
         local_only=True, inference_endpoint='http://127.0.0.1:18610/v1', physical_request_concurrency_cap=8,
         scenario_concurrency=8, total_scenarios=len(inventory), total_rounds=sum(x['rounds'] for x in inventory),
         admitted_scenarios=len(eligible), admitted_rounds=sum(x['rounds'] for x in inventory if x['status']=='queued'),
         pool_variant='Qwen main/llm/vlm; omni omitted because no local audio-capable model',
         limitations='Not reference Gemma pool. Audio-containing scenarios and dataset-invalid scenarios remain blocked, not model failures. No dynamic sampling recovery.',
         proxies_unset=True))
    old = ROOT / 'artifacts/clawarena_team_smoke_round305_20261018/smoke_config.yaml'
    cfg = yaml.safe_load(old.read_text())
    for key in ('llm', 'vlm'):
        cfg['model_pool'][key]['api_base'] = 'http://127.0.0.1:18721/v1'
        cfg['model_pool'][key]['name'] = 'Qwen3.5-35B-A3B-local-' + key
    cfg['model_pool']['omni'] = None
    cfg['probe'] = dict(enabled=True, timeout_sec=60, max_tokens=4)
    cfg['paths']['concurrency'] = 8
    cfg['paths']['data'] = str(DATA)
    cfg['scenario'] = dict(retry=3)
    (DEST / 'config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    model = json.loads((ROOT / 'artifacts/clawarena_team_smoke_round305_20261018/main_model.json').read_text())
    model['main']['api_base'] = 'http://127.0.0.1:18721/v1'
    save('main_model.json', model)
    proxy_log = (DEST / 'gateway.log').open('a')
    proxy = subprocess.Popen([str(PYTHON), str(ROOT / 'scripts/clawarena_local_proxy_round306.py')],
                             cwd=ROOT, env=env, stdout=proxy_log, stderr=subprocess.STDOUT)
    child = None
    try:
        import httpx
        for _ in range(40):
            if proxy.poll() is not None:
                raise RuntimeError('Local gateway exited; see gateway.log')
            try:
                if httpx.get('http://127.0.0.1:18721/health', trust_env=False, timeout=2).status_code == 200:
                    break
            except httpx.TransportError:
                time.sleep(0.5)
        else:
            raise RuntimeError('Local gateway did not become ready')
        command = [str(CLI), 'run', '-d', str(DATA), '-t', ','.join(eligible), '--config', str(DEST/'config.yaml'),
                   '-m', json.dumps(model), '-c', '8', '-o', str(DEST/'runs')]
        run_log = (DEST / 'run.log').open('a')
        child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=run_log, stderr=subprocess.STDOUT)
        save('launch.json', dict(started_at=utc(), controller_pid=os.getpid(), child_pid=child.pid,
             gateway_pid=proxy.pid, command=command, proxies_unset=True))
        while child.poll() is None:
            progress(child)
            time.sleep(30)
        progress(child)
        save('terminal.json', dict(finished_at=utc(), exit_code=child.returncode,
             remaining_blocked_scenarios=[x for x in inventory if x['status']=='blocked']))
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
        proxy.terminate()
        proxy.wait(timeout=15)

if __name__ == '__main__':
    main()
