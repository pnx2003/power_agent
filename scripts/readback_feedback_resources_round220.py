"""Independently reconcile completed feedback trials against original task limits."""
from datetime import datetime, timezone
import argparse
import json
from pathlib import Path
import tomllib

from scripts.tb21_full80k_round84 import official_score_valid


def main(study):
    art = Path('/cpfs01/pnx/power_agent/artifacts')
    method = {206:'screen_feedback',215:'native_feedback',226:'native_public_progress',255:'length_thought',269:'singleton_length'}[study]
    tag = f'qwen35_{method}_screen_round{study}_20261017'
    manifest = json.loads((art / f'tb21_manifest_{tag}.json').read_text())
    source = Path(manifest['source_snapshot'])
    checks = []
    for row in manifest['rows']:
        directory = Path(row['outcome']).parent
        if not (directory / 'outcome.json').exists():
            continue
        outcome = json.loads((directory / 'outcome.json').read_text())
        if outcome['phase'] != 'terminal':
            continue
        config = json.loads((directory / 'config.json').read_text())
        lock = json.loads((directory / 'lock.json').read_text())
        task_path = Path(config['task']['path'])
        task = tomllib.loads((task_path / 'task.toml').read_text())
        expected = [task['environment']['memory_mb'] * 1024**2,
                    int(task['environment']['cpus'] * 1e9)]
        resources = [json.loads(line) for line in
                     (directory / 'resource-readback.jsonl').read_text().splitlines()]
        resource_ok = len({r['container'] for r in resources}) >= 3 and all(
            r['actual'] == expected and r['expected'] == expected and r['passed'] for r in resources)
        public_ok = all((source / 'task_public_inputs' / row['task'] / name).read_bytes()
                        == (task_path / name).read_bytes() for name in ['instruction.md', 'task.toml'])
        limits_ok = (config['agent'].get('override_timeout_sec') is None
            and lock['timeout_multiplier'] == 1 and lock['verifier'] == {'disable': False}
            and config['agent']['kwargs']['sampling_budget_sec'] == task['agent']['timeout_sec']
            and config['agent']['kwargs']['llm_kwargs']['max_tokens'] == 80000)
        usage = dict(responses=0, known_input_tokens=0, known_output_tokens=0)
        with (directory / 'physical-rpc.jsonl').open() as stream:
            for line in stream:
                response = json.loads(line)
                usage['responses'] += 1
                usage['known_input_tokens'] += response['usage'].get('prompt_tokens', 0)
                usage['known_output_tokens'] += response['usage'].get('completion_tokens', 0)
        rpc = outcome['physical_RPC']
        usage_ok = all(rpc[k] == value for k, value in usage.items()) and (
            outcome['output_charge'] == usage['known_output_tokens'])
        check = dict(task=row['task'], arm=row['arm'], endpoint=row['endpoint'],
            official_grade_valid=official_score_valid(outcome), raw_reward=outcome.get('raw_reward'),
            original_exception=outcome.get('original_exception'),
            resource_vectors_equal_original_task=resource_ok,
            public_inputs_match_registration=public_ok,
            original_agent_verifier_limits_and_reply_cap=limits_ok,
            cleanup_complete=outcome['cleanup_complete'],
            physical_returned_usage_matches_counter=usage_ok,
            requests=rpc['requests'], **usage,
            unknown_final_usage_requests=rpc['requests']-usage['responses'],
            output_charge_verified=outcome['output_charge_verified'],
            environment_build_timeout_multiplier=config['environment_build_timeout_multiplier'])
        checks.append(check)
    audit = json.loads((art / f'sampling_mechanism_audit_{tag}.json').read_text())
    result = dict(at=datetime.now(timezone.utc).isoformat(), study=study,
        registered_attempts=len(manifest['rows']), terminal_checked=len(checks),
        all_attempts_terminal=len(checks) == len(manifest['rows']),
        valid_official_grades=sum(r['official_grade_valid'] for r in checks),
        all_resource_cleanup_limit_checks=bool(checks) and all(all(r[k] for k in [
            'resource_vectors_equal_original_task', 'public_inputs_match_registration',
            'original_agent_verifier_limits_and_reply_cap', 'cleanup_complete',
            'physical_returned_usage_matches_counter']) for r in checks),
        mechanism_checked=audit['terminal_checked'],
        all_mechanism_consistent=audit['all_checked_consistent'],
        costs={k:sum(r[k] for r in checks) for k in ['requests', 'responses',
            'known_input_tokens', 'known_output_tokens', 'unknown_final_usage_requests']},
        complete_cost_accounting=bool(checks) and all(r['output_charge_verified'] for r in checks),
        checks=checks, task_gain_proven=False,
        scope='Completed original attempts only; pending attempts excluded explicitly. '
              'Original task CPU/memory, agent/verifier limits, public inputs, reply80k and '
              'all returned RPC usage. Build wait multiplier10 is inherited infrastructure. '
              'Unknown grades and missing usage remain unknown; no efficacy conclusion.')
    (art / f'feedback_resource_usage_readback_round220_study{study}_20261017.json').write_text(
        json.dumps(result, indent=2) + '\n')
    print(json.dumps({k:v for k,v in result.items() if k != 'checks'}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('study', type=int, choices=[206, 215, 226, 255, 269])
    main(parser.parse_args().study)
