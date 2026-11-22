"""Completed query diagnostics only; never send verifier findings to actors."""
import ast
from datetime import datetime, timezone
import json
from pathlib import Path
import re

ART = Path('/cpfs01/pnx/power_agent/artifacts')
TAG = 'qwen35_length_thought_screen_round255_20261017'


def main():
    manifest = json.loads((ART/f'tb21_manifest_{TAG}.json').read_text())
    records, pending = [], []
    for row in manifest['rows']:
        if row['task'] != 'query-optimize':continue
        path = Path(row['outcome']);outcome = json.loads(path.read_text())
        if outcome['phase'] != 'terminal':
            pending.append(row['arm']);continue
        directory = path.parent
        stdout = directory/'verifier/test-stdout.txt'
        text = stdout.read_text() if stdout.exists() else ''
        runtime = next((ast.literal_eval(line) for line in text.splitlines()
                        if line.startswith("{'iterations':")), None)
        samples = []
        with (directory/'agent/cumulative_mcmc_events.jsonl').open() as stream:
            for line in stream:
                event = json.loads(line)
                if event.get('event') == 'sample':samples.append(event)
        parsed, errors = [], 0
        for sample in samples:
            try:action = json.loads(sample['response'])
            except json.JSONDecodeError:
                errors += 1;continue
            commands = '\n'.join(c['keystrokes'] for c in action.get('commands', []))
            public_times = re.findall(r'Execution Time:\s*([\d.]+)\s*ms', sample['terminal_output'])
            parsed.append(dict(sample_id=sample['sample_id'], commands=len(action.get('commands', [])),
                explain_in_command=bool(re.search(r'\bEXPLAIN\b', commands, re.I)),
                create_index_in_command=bool(re.search(r'CREATE\s+(?:UNIQUE\s+)?INDEX', commands, re.I)),
                sql_write_in_command=bool(re.search(r'(?:cat|tee|write_text).*\.sql', commands, re.I|re.S)),
                public_execution_times_ms=[float(v) for v in public_times],
                task_complete=action.get('task_complete')))
        records.append(dict(arm=row['arm'], raw_reward=outcome.get('raw_reward'),
            original_exception_type=(outcome.get('original_exception') or {}).get('exception_type'),
            passed_tests=re.findall(r'^PASSED (.+)$', text, re.M),
            failed_tests=re.findall(r'^FAILED (.+?)(?: -|$)', text, re.M),
            original_runtime_summary=runtime, verifier_source=str(stdout),
            physical_RPC=outcome['physical_RPC'], output_charge_verified=outcome['output_charge_verified'],
            cleanup_complete=outcome['cleanup_complete'], published_samples=len(samples),
            response_json_errors=errors, commands_total=sum(r['commands'] for r in parsed),
            samples_with_explain=sum(r['explain_in_command'] for r in parsed),
            samples_with_create_index=sum(r['create_index_in_command'] for r in parsed),
            samples_with_sql_write=sum(r['sql_write_in_command'] for r in parsed),
            public_execution_times_ms=[v for r in parsed for v in r['public_execution_times_ms']],
            final_public_action_complete=parsed[-1]['task_complete'] if parsed else None,
            public_action_features=parsed))
    result = dict(at=datetime.now(timezone.utc).isoformat(), records=records, pending_arms=pending,
        new_model_calls=0, new_environment_calls=0, task_gain_proven=False,
        scope='Original completed verifier diagnostics and existing public action features only. '
              'No grader rerun, actor feedback, task-specific policy change, or score replacement. '
              'Counts do not prove causes of performance differences; pending trajectories excluded.')
    (ART/'length_thought_completed_query_diagnostics_round266_20261017.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({**result, 'records':[{k:v for k,v in r.items() if k != 'public_action_features'} for r in records]}))


if __name__ == '__main__':main()
