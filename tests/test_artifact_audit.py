import json

from scripts.audit_artifact_mcmc import audit


def test_discarded_generation_is_counted_in_usage_but_not_selected_steps(tmp_path):
    trial = tmp_path / 'trial'
    agent = trial / 'agent'
    agent.mkdir(parents=True)
    events = [
        dict(event='model_generation', output_tokens=2),
        dict(event='generation_incomplete', sample_id=1, discarded=True, completion_token_ids=[1, 2]),
        dict(event='model_generation', output_tokens=3),
        dict(event='sample', sample_id=2, completion_token_ids=[3, 4, 5]),
        dict(event='checkpoint_saved', sample_id=2),
        dict(event='environment_promoted', selected_sample_ids=[2]),
    ]
    (agent / 'cumulative_mcmc_events.jsonl').write_text(''.join(
        json.dumps(dict(timestamp='2026-09-09T00:00:00+00:00', **e)) + '\n' for e in events))
    (agent / 'accepted_state.json').write_text(json.dumps({'selected_sample_ids': [2]}))
    (agent / 'trajectory.json').write_text(json.dumps({
        'steps': [{'source': 'agent', 'metrics': {'completion_token_ids': [3, 4, 5]}}],
        'final_metrics': {'total_completion_tokens': 5},
    }))
    assert audit(tmp_path)['issues'] == []
