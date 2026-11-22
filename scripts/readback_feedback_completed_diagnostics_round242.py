"""Offline completed-task diagnostics; never feed verifier findings to actors."""
import ast
from datetime import datetime, timezone
import json
from pathlib import Path
import re


ART = Path('/cpfs01/pnx/power_agent/artifacts')


def records(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.endswith('\n')]


def main():
    tag = 'qwen35_native_feedback_screen_round215_20261017'
    manifest = json.loads((ART/f'tb21_manifest_{tag}.json').read_text())
    diagnostics = []
    for row in manifest['rows']:
        if row['task'] != 'query-optimize':
            continue
        directory = Path(row['outcome']).parent
        outcome = json.loads(Path(row['outcome']).read_text())
        assert outcome['phase'] == 'terminal'
        stdout = directory/'verifier/test-stdout.txt'
        text = stdout.read_text()
        summary = next((ast.literal_eval(line) for line in text.splitlines()
                        if line.startswith("{'iterations':")), None)
        diagnostics.append(dict(arm=row['arm'], raw_reward=outcome['raw_reward'],
            source=str(stdout), passed_tests=re.findall(r'^PASSED (.+)$', text, re.M),
            failed_tests=re.findall(r'^FAILED (.+?)(?: -|$)', text, re.M),
            original_runtime_summary=summary))

    tag = 'qwen35_native_public_progress_screen_round226_20261017'
    manifest = json.loads((ART/f'tb21_manifest_{tag}.json').read_text())
    row = next(r for r in manifest['rows'] if r['task']=='query-optimize'
               and r['arm']=='native_public_progress')
    directory = Path(row['outcome']).parent
    outcome = json.loads(Path(row['outcome']).read_text())
    assert outcome['phase'] == 'terminal'
    events = records(directory/'agent/cumulative_mcmc_events.jsonl')
    samples = {e['sample_id']:e for e in events if e.get('event')=='sample'}
    modes = [e for e in events if e.get('event')=='native_public_progress_mode']
    requests = records(directory/'native_public_progress_requests_round225.jsonl')
    returned = {e['serial']:e for e in records(directory/'physical-rpc.jsonl')}
    interventions = []
    for mode in modes:
        if not mode['repeated_action'] or mode['public_error']:
            continue
        before = samples[mode['sample_id']]
        action = json.loads(before['response'])
        commands = tuple(c['keystrokes'] for c in action['commands'] if c['keystrokes'].strip())
        matching = []
        for sample_id, sample in samples.items():
            if sample_id > mode['sample_id']:
                continue
            try:
                other = json.loads(sample['response'])
            except json.JSONDecodeError:
                continue
            other_commands = tuple(c['keystrokes'] for c in other.get('commands', [])
                                   if c['keystrokes'].strip())
            if other_commands == commands and sample['terminal_output']==before['terminal_output']:
                matching.append(sample_id)
        request = next(r for r in requests if r['at'] >= mode['timestamp'])
        latest_mode = [m for m in modes if m['timestamp'] <= request['at']][-1]
        after = samples[mode['sample_id']+1]
        next_commands = tuple(c['keystrokes'] for c in json.loads(after['response'])['commands']
                              if c['keystrokes'].strip())
        interventions.append(dict(preceding_sample_id=mode['sample_id'],
            exact_command_and_terminal_output_matching_sample_ids=matching,
            public_error=mode['public_error'], repeated_action=mode['repeated_action'],
            recorded_occurrences=mode['identical_action_output_occurrences'],
            latest_mode_at_request_matches=latest_mode==mode,
            request_serial=request['serial'], physical_return_present=request['serial'] in returned,
            actual_sampling_params={k:request['payload']['sampling_params'][k]
                for k in ['temperature','presence_penalty','top_p','top_k']},
            subsequent_sample_id=after['sample_id'], subsequent_tokens=len(after['completion_token_ids']),
            subsequent_commands_changed=commands!=next_commands,
            final_raw_reward=outcome['raw_reward']))
    result = dict(at=datetime.now(timezone.utc).isoformat(),
        completed_query_verifier_diagnostics=diagnostics,
        novel_repeat_only_interventions=interventions, task_gain_proven=False,
        scope='Offline original completed verifier stdout and public trajectory reconciliation. '
              'No grader rerun, no actor feedback, no task-specific policy change, no score replacement. '
              'Changed subsequent action does not establish counterfactual improvement.')
    (ART/'feedback_completed_diagnostics_round242_20261017.json').write_text(
        json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':
    main()
