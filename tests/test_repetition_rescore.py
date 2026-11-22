import json

import pytest

from scripts.audit_artifact_mcmc import audit
from scripts.rescore_repetition_proposal import rescore


def test_offline_rescore_and_audit_reconstruct_penalty_without_future_state(tmp_path):
    trial = tmp_path / 'task__test' / 'agent'
    trial.mkdir(parents=True)
    events = [{'event': 'root_snapshot', 'alpha': 2, 'proposal_temperature': 0.5,
               'repetition_penalty': 2, 'cwd': '/app'}]
    for i, command in [(1, 'cat README.md'), (2, 'cat API.md'), (3, 'cat README.md')]:
        events.extend([
            {'event': 'sample', 'sample_id': i,
             'response': json.dumps({'commands': [{'keystrokes': command}]}),
             'terminal_output': 'documentation', 'base_logprobs': [-1], 'proposal_logprobs': [-1],
             'completion_token_ids': [1]},
            {'event': 'checkpoint_saved', 'sample_id': i, 'cwd': '/app'},
        ])
    events.extend([
        {'event': 'checkpoint_loaded', 'sample_id': 1},
        {'event': 'prefix_reused', 'context_sample_ids': [1], 'prefix_commands_reexecuted': 0},
        {'event': 'proposal', 'stage': 6, 'iteration': 0, 'cut_point': 1,
         'current_sample_ids': [1, 3], 'proposed_sample_ids': [1, 2],
         'current_cut_points': [0, 1], 'proposed_cut_points': [0, 1],
         'current_base': -2, 'proposed_base': -2, 'current_proposal': -2, 'proposed_proposal': -2,
         'power_log_acceptance_ratio': 0, 'log_acceptance_ratio': 2, 'log_uniform': -0.2,
         'accepted': True, 'repetition_penalty': 2, 'repetition_log_adjustment': 2,
         'current_repetition_matches': [{'sample_id': 3, 'previous_sample_id': 1, 'period': 1}],
         'proposed_repetition_matches': []},
    ])
    for event in events:
        event['timestamp'] = '2026-09-11T00:00:00Z'
    path = trial / 'cumulative_mcmc_events.jsonl'
    path.write_text(''.join(json.dumps(e) + '\n' for e in events))
    assert audit(tmp_path)['issues'] == []
    events[-1]['log_acceptance_ratio'] = 0
    path.write_text(''.join(json.dumps(e) + '\n' for e in events))
    assert [trial.parent.name, 'MH ratio mismatch'] in audit(tmp_path)['issues']
    # The offline comparison must stop at the selected proposal rather than
    # use a later state update or unfinished log record from an active job.
    events[-1]['log_acceptance_ratio'] = 2
    events.append({'event': 'checkpoint_deferred', 'sample_id': 3})
    path.write_text(''.join(json.dumps(e) + '\n' for e in events) + '{"event":')
    result = rescore(path, 6, 0, [0, 2, 5])
    assert result['repeat_count_advantage'] == 1
    assert [row['log_acceptance_ratio'] for row in result['sweep']] == pytest.approx([0, 2, 5])
