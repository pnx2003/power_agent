"""Compare TB task deadlines and classify historical response-boundary timeouts."""
import collections
from datetime import datetime
import json
import mmap
from pathlib import Path
import re
import time
import tomllib

ROOT = Path('/cpfs01/pnx/power_agent')
TASKS = Path('/cpfs01/pnx/terminal-bench-2-1/tasks')
DEST = ROOT / 'artifacts/tb_timeout_audit_round450_20261031'


def read(path):
    return json.loads(path.read_text())


def read_outcome(path):
    # Outcome metadata can contain hundreds of MB of recorded prompts. The
    # audit needs only the small top-level accounting and three sampler fields.
    with path.open('rb') as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
        marker = data.find(b'"actor_metadata":')
        if marker < 0:
            return json.loads(data[:])
        header = data[:marker].rstrip().removesuffix(b',') + b'}'
        outcome = json.loads(header)
        metadata = {}
        for key in ['sampler_stop_reason', 'sampling_budget_sec', 'sampling_boundary_reserve_sec']:
            match = re.search(rb'"' + key.encode() + rb'":\s*("[^"\\]*"|null|[0-9.eE+-]+)', data)
            if match:
                metadata[key] = json.loads(match[1])
        outcome['actor_metadata'] = dict(metadata=dict(cumulative_mcmc_power=metadata))
        return outcome


def execution_timing(path):
    with path.open('rb') as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
        match = re.search(rb'"agent_execution":\s*(\{[^{}]*\}|null)', data)
        return json.loads(match[1]) if match else {}


def seconds(start, finish):
    return (datetime.fromisoformat(finish.replace('Z', '+00:00')) -
            datetime.fromisoformat(start.replace('Z', '+00:00'))).total_seconds()


def main():
    folders = sorted((ROOT / 'artifacts/main_ablation_round404_20261027/local/campaign/jobs').glob('terminalbench_*_s111'))
    folders += [ROOT / 'artifacts/progress_exploration_round355_20261025/jobs/38_typed_adaptive_stall_s111',
                ROOT / 'artifacts/qwen36_tb21_main_round443_20261031/jobs/terminalbench_main_tb404_s111']
    official = {p.parent.name: tomllib.loads(p.read_text()) for p in TASKS.glob('*/task.toml')}
    jobs, examples, config_checks = [], [], []
    request_pattern = re.compile(rb'"serial":\s*(\d+),\s*"at":\s*"([^"]+)"')
    for folder in folders:
        if not (folder / 'terminal_manifest.json').exists():
            continue
        manifest = read(folder / 'terminal_manifest.json')
        scores = read(folder / 'terminal_scores.json')
        selected = set(scores.get('selected_outcomes', {}).values())
        counts, selected_stops = collections.Counter(), collections.Counter()
        response_timeouts, selected_internal = [], []
        for row in manifest['rows']:
            path = Path(row['outcome'])
            if not path.exists():
                continue
            outcome = read_outcome(path)
            error = (outcome.get('original_exception') or {}).get('exception_type')
            metadata = ((outcome.get('actor_metadata') or {}).get('metadata') or {}).get('cumulative_mcmc_power', {})
            stop = metadata.get('sampler_stop_reason')
            counts[error or outcome.get('phase', 'unknown')] += 1
            if str(path) in selected:
                selected_stops[stop or 'unrecorded'] += 1
            is_timeout = error == 'AgentTimeoutError' or stop in ['TimeoutError', 'CancelledError']
            if not is_timeout:
                continue
            directory = path.parent
            result_path = directory / 'result.json'
            execution = (execution_timing(result_path) if result_path.exists() else {}) or {}
            rpc = outcome.get('physical_RPC') or {}
            record = dict(job=folder.name, task=row['task'], attempt=row.get('attempt'),
                outcome=str(path), selected_valid=str(path) in selected, exception=error,
                sampler_stop=stop, reward=outcome.get('raw_reward'), physical_rpc=rpc,
                agent_execution=execution, sampling_budget=metadata.get('sampling_budget_sec'),
                boundary_reserve=metadata.get('sampling_boundary_reserve_sec'))
            requests = directory / 'native_public_progress_requests_round225.jsonl'
            latest = None
            if requests.exists():
                with requests.open('rb') as stream:
                    for line in stream:
                        match = request_pattern.search(line[:300])
                        if match:
                            latest = dict(serial=int(match[1]), at=match[2].decode())
            if latest and rpc.get('requests', 0) > rpc.get('responses', 0):
                record['pending_http_request'] = latest
                if execution.get('finished_at'):
                    record['pending_http_seconds_until_agent_end'] = seconds(latest['at'], execution['finished_at'])
                response_timeouts.append(record)
            if str(path) in selected and stop in ['TimeoutError', 'CancelledError']:
                selected_internal.append(record)
            if error == 'AgentTimeoutError' or record.get('pending_http_request'):
                examples.append(record)
        for task in manifest['job']['tasks']:
            row = next(r for r in reversed(manifest['rows']) if r['task'] == task)
            config = read(Path(row['configuration']))
            task_config = official[task]
            multiplier = config.get('timeout_multiplier', 1.)
            am = config.get('agent_timeout_multiplier')
            vm = config.get('verifier_timeout_multiplier')
            am = multiplier if am is None else am
            vm = multiplier if vm is None else vm
            agent = config['agent']
            verifier = config.get('verifier', {})
            agent_sec = (agent.get('override_timeout_sec') or task_config['agent']['timeout_sec']) * am
            verifier_sec = (verifier.get('override_timeout_sec') or task_config['verifier']['timeout_sec']) * vm
            config_checks.append(dict(job=folder.name, task=task,
                official_agent=task_config['agent']['timeout_sec'], effective_agent=agent_sec,
                official_verifier=task_config['verifier']['timeout_sec'], effective_verifier=verifier_sec,
                sampling_budget=agent.get('kwargs', {}).get('sampling_budget_sec'),
                sampling_reserve=agent.get('kwargs', {}).get('sampling_boundary_reserve_sec'),
                request_timeout=agent.get('kwargs', {}).get('llm_kwargs', {}).get('request_timeout_sec'),
                environment_build_multiplier=config.get('environment_build_timeout_multiplier', multiplier)))
        jobs.append(dict(job=folder.name, attempts=len(manifest['rows']), selected_valid=len(selected),
            exception_counts=dict(counts), selected_sampler_stops=dict(selected_stops),
            response_pending_timeouts=response_timeouts, selected_internal_timeouts=selected_internal))
    summary = dict(at=time.time(), checked_configurations=len(config_checks),
        agent_deadline_mismatches=[c for c in config_checks if c['official_agent'] != c['effective_agent']],
        verifier_deadline_mismatches=[c for c in config_checks if c['official_verifier'] != c['effective_verifier']],
        environment_build_multipliers=dict(collections.Counter(str(c['environment_build_multiplier']) for c in config_checks)),
        sampling_reserves=dict(collections.Counter(str(c['sampling_reserve']) for c in config_checks)),
        timeout_attempts_with_pending_response=sum(len(j['response_pending_timeouts']) for j in jobs),
        selected_internal_timeouts=sum(len(j['selected_internal_timeouts']) for j in jobs),
        causal_limit='Pending HTTP responses prove long response waits; historical client records do not separate server queuing, generation, transfer, or worker failure. High concurrency is a possible contributor, not established causation.')
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST / 'audit.json').write_text(json.dumps(dict(summary=summary, jobs=jobs,
        timeout_examples=examples, configurations=config_checks), indent=2) + '\n')
    print(json.dumps(summary, indent=2))
    print('per_job', json.dumps([dict(job=j['job'], counts=j['exception_counts'],
        selected_stops=j['selected_sampler_stops'], pending=len(j['response_pending_timeouts'])) for j in jobs]))


if __name__ == '__main__':
    main()
