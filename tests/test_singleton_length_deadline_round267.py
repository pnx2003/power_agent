import copy
import json

import pytest

from test_singleton_length_thought_round264 import model_for, run, sample
from test_length_thought_deadline_round256 import write_trial
from scripts.audit_singleton_length_round267 import SupportReplay, audit_reply, audit_trial


def production_reply(enabled=True):
    model, _, wire = model_for([([7]*1024, 'length', 2), ([8]*1024, 'length', 1),
                                ([9, 248069], 'stop', 1), ([10, 248046], 'stop', 2)],
                               enabled=enabled, cap=2052)
    published = sample(run(model, 2052))
    return model, wire, published


@pytest.mark.parametrize('enabled', [True, False])
def test_complete_trial_replays_each_actual_support_and_policy(enabled, tmp_path):
    model, wire, published = production_reply(enabled)
    write_trial(tmp_path, model, wire, published)
    arm = 'singleton_length_thought_native' if enabled else 'chunk_length_thought_control'
    result = audit_trial(tmp_path, arm, reply_cap=2052)
    assert result['all_checked_consistent'] and result['samples_checked'] == 1
    assert result['physical_requests'] == result['physical_responses'] == 4


@pytest.mark.parametrize('returned', [0, 1, 2, 3])
def test_original_deadline_keeps_pending_code_native_or_action_unknown(tmp_path, returned):
    model, wire, _ = production_reply()
    write_trial(tmp_path, model, wire, None, returned=returned, deadline=True)
    result = audit_trial(tmp_path, 'singleton_length_thought_native', reply_cap=2052)
    assert result['all_checked_consistent'] and result['samples_checked'] == 0
    assert result['unknown_usage_request_serials'] == [returned+1]
    assert result['known_returned_tokens'] == sum(len(w['response']['meta_info']['output_token_logprobs']) for w in wire[:returned])
    if returned:
        check = result['interrupted_final_replies'][0]['audit']
        assert not check['published_reply_checked'] and check['pending_response_unknown']


@pytest.mark.parametrize('mutation', ['profile', 'prefix', 'cap', 'missing'])
def test_wrong_pending_policy_or_missing_continuation_is_rejected(mutation):
    _, wire, _ = production_reply()
    pending = copy.deepcopy(wire[2]['payload'])
    if mutation == 'profile':pending['sampling_params']['top_k'] = 20
    elif mutation == 'prefix':pending['input_ids'][-1] = 999
    elif mutation == 'cap':pending['sampling_params']['max_new_tokens'] = 80000
    else:pending = None
    assert not audit_reply(wire[:2], None, reply_cap=2052, pending_payload=pending)['consistent']


def test_complete_model_reply_interrupted_in_poll_has_no_fabricated_sample(tmp_path):
    model, wire, _ = production_reply()
    write_trial(tmp_path, model, wire, None, deadline=True, poll=True)
    result = audit_trial(tmp_path, 'singleton_length_thought_native', reply_cap=2052)
    assert result['all_checked_consistent'] and result['samples_checked'] == 0
    final = result['interrupted_final_replies'][0]['audit']
    assert final['unpublished_deadline_reply'] and not final['published_reply_checked']


def test_unknown_request_needs_original_deadline_and_correct_returned_charge(tmp_path):
    model, wire, _ = production_reply()
    write_trial(tmp_path, model, wire, None, returned=2)
    assert not audit_trial(tmp_path, 'singleton_length_thought_native', reply_cap=2052)['all_checked_consistent']
    write_trial(tmp_path, model, wire, None, returned=2, deadline=True)
    p = tmp_path/'outcome.json';o = json.loads(p.read_text());o['output_charge'] += 1;p.write_text(json.dumps(o))
    assert not audit_trial(tmp_path, 'singleton_length_thought_native', reply_cap=2052)['all_checked_consistent']


def test_recorded_support_counts_are_reconstructed_from_actual_logits(tmp_path):
    model, wire, published = production_reply()
    write_trial(tmp_path, model, wire, published)
    p = tmp_path/'agent/code_recipe_steps_round157.jsonl'
    records = [json.loads(line) for line in p.read_text().splitlines()]
    records[0]['retained_counts'] = [1]*1024
    p.write_text(''.join(json.dumps(r)+'\n' for r in records))
    result = audit_trial(tmp_path, 'singleton_length_thought_native', reply_cap=2052)
    assert not result['all_checked_consistent']
    assert any(e['kind'] == 'returned_support_record' for e in result['errors'])


def test_replay_carries_native_latch_from_linked_prior_physical_reply():
    model, _, wire = model_for([([7]*1024, 'length', 1), ([8], 'length', 1),
                                ([9, 248069], 'stop', 1), ([10, 248046], 'stop', 2)], cap=1029)
    first = run(model, 1025)
    second = run(model, 80000, prior=first[0])
    replay = SupportReplay()
    assert replay.audit_reply(wire[:2], sample(first), reply_cap=1025)['consistent']
    check = replay.audit_reply(wire[2:], sample(second), reply_cap=1029, reply_prefix_ids=first[0])
    assert check['consistent'] and check['trigger_at_reply_tokens'] == 1024
    assert not SupportReplay().audit_reply(wire[2:], sample(second), reply_cap=1029,
                                         reply_prefix_ids=first[0])['consistent']
