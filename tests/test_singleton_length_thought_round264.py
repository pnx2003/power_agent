import asyncio
import copy
import math
from types import SimpleNamespace

import pytest

from power_agent.singleton_length_thought_round264 import SingletonLengthThoughtLLM
from power_agent.singleton_length_audit_round264 import audit_singleton_length_reply


def telemetry(ids, count=1, native=False):
    raw, tops = [], []
    for token in ids:
        if native:
            raw.append([math.log(.001), token, None])
            tops.append([[math.log(.95/64), 140000+j, None] for j in range(64)])
        else:
            p = .96 if count == 1 else .6
            raw.append([math.log(p), token, None])
            tops.append([[math.log(p), token, None], [math.log(1-p-.01), 88, None],
                         [math.log(.01), 89, None]])
    return dict(output_token_logprobs=raw, output_top_logprobs=tops)


def model_for(replies, *, enabled=True, cap=80000):
    model = object.__new__(SingletonLengthThoughtLLM)
    model.phase_think_end_id = 248069
    model.phase_existing_reply_ids = []
    model.phase_records, model.recipe_records = [], []
    model.phase_reply_serial = 0
    model.phase_emit = model.recipe_emit = lambda record:None
    model.stop_token_ids = [248044, 248046]
    model.max_tokens = cap
    model.early_singleton_enabled = enabled
    model._reset_support([])
    charges, wire = [], []
    model.returned_budget = SimpleNamespace(allowance=lambda n:n, charge=charges.append)
    remaining = iter(replies)
    async def generate(payload):
        ids, finish, count = next(remaining)
        meta = telemetry(ids, count, payload['sampling_params']['top_k'] == -1)
        meta['finish_reason'] = dict(type=finish)
        response = dict(meta_info=meta)
        wire.append(dict(payload=copy.deepcopy(payload), response=response))
        return response
    model._post_generate = generate
    return model, charges, wire


def run(model, cap, context=(100,), prior=()):
    model.phase_existing_reply_ids = list(prior)
    return asyncio.run(model._generate_suffix_at_temperature(
        list(context)+list(prior), cap, SimpleNamespace(add_meta=lambda *a, **kw:None), .6))


def sample(result):
    ids, base, q, _ = result
    return dict(completion_token_ids=ids, base_logprobs=base, proposal_logprobs=q)


def test_natural_close_before_boundary_uses_only_code():
    model, charges, wire = model_for([([7]*600+[248069], 'stop', 1), ([9, 248046], 'stop', 2)], cap=1024)
    result = run(model, 1024)
    assert result[-1] and charges == [601, 2]
    assert [w['payload']['sampling_params']['top_k'] for w in wire] == [20, 20]
    assert audit_singleton_length_reply(wire, sample(result), reply_cap=1024)['consistent']


@pytest.mark.parametrize('enabled', [True, False])
def test_same_chunk_control_isolates_early_trigger_and_natural_code_action(enabled):
    model, charges, wire = model_for([([7]*1024, 'length', 1), ([8, 248069], 'stop', 1),
                                     ([9, 248046], 'stop', 2)], enabled=enabled, cap=1028)
    result = run(model, 1028)
    assert charges == [1024, 2, 2] and result[-1]
    assert [w['payload']['sampling_params']['top_k'] for w in wire] == [20, -1 if enabled else 20, 20]
    assert wire[1]['payload']['input_ids'] == [100]+[7]*1024
    assert wire[2]['payload']['input_ids'] == [100]+[7]*1024+[8, 248069]
    check = audit_singleton_length_reply(wire, sample(result), reply_cap=1028, early_enabled=enabled)
    assert check['consistent'] and check['trigger_at_reply_tokens'] == (1024 if enabled else None)


def test_recent_support_at_check_boundary_is_required():
    replies = [([7]*1024, 'length', 2), ([8]*1024, 'length', 1),
               ([9, 248069], 'stop', 1), ([10, 248046], 'stop', 2)]
    model, _, wire = model_for(replies, cap=2052)
    result = run(model, 2052)
    assert [w['payload']['sampling_params']['top_k'] for w in wire] == [20, 20, -1, 20]
    check = audit_singleton_length_reply(wire, sample(result), reply_cap=2052)
    assert check['consistent'] and check['trigger_at_reply_tokens'] == 2048


@pytest.mark.parametrize('enabled', [True, False])
def test_8192_fallback_remains_for_nonsingleton_thought(enabled):
    replies = [([7]*1024, 'length', 2)]*8+[([8, 248069], 'stop', 1), ([9, 248046], 'stop', 2)]
    model, charges, wire = model_for(replies, enabled=enabled, cap=8196)
    result = run(model, 8196)
    assert [w['payload']['sampling_params']['top_k'] for w in wire] == [20]*8+[-1, 20]
    assert sum(charges) == len(result[0]) == 8196
    check = audit_singleton_length_reply(wire, sample(result), reply_cap=8196, early_enabled=enabled)
    assert check['consistent'] and check['trigger_reason'] == 'length_8192'


def test_logical_cap_does_not_restart_at_native_transition():
    model, charges, wire = model_for([([7]*1024, 'length', 1), ([8]*1025, 'length', 1)], cap=2049)
    result = run(model, 80000)
    assert not result[-1] and 248069 not in result[0]
    assert charges == [1024, 1025] and len(result[0]) == 2049
    assert [w['payload']['sampling_params']['max_new_tokens'] for w in wire] == [1024, 1025]
    assert audit_singleton_length_reply(wire, sample(result), reply_cap=2049)['consistent']


def test_open_continuation_preserves_real_support_across_partial_chunks():
    model, charges, wire = model_for([([7]*1023, 'length', 1), ([7], 'length', 1),
                                     ([8, 248069], 'stop', 1), ([9, 248046], 'stop', 2)], cap=1028)
    first = run(model, 1023)
    second = run(model, 80000, prior=first[0])
    assert charges == [1023, 1, 2, 2]
    assert [w['payload']['sampling_params']['max_new_tokens'] for w in wire] == [1023, 1, 4, 2]
    assert [w['payload']['sampling_params']['top_k'] for w in wire] == [20, 20, -1, 20]
    assert second[-1] and len(first[0])+len(second[0]) == 1028
    assert model.support_trigger_at == 1024


def test_native_latch_survives_nonboundary_continuation_and_fresh_reply_resets():
    replies = [([7]*1024, 'length', 1), ([8], 'length', 1),
               ([9, 248069], 'stop', 1), ([10, 248046], 'stop', 2),
               ([11, 248069], 'stop', 2), ([12, 248046], 'stop', 2)]
    model, _, wire = model_for(replies, cap=1029)
    first = run(model, 1025)
    second = run(model, 80000, prior=first[0])
    assert second[-1] and [w['payload']['sampling_params']['top_k'] for w in wire] == [20, -1, -1, 20]
    fresh = run(model, 1029)
    assert fresh[-1] and model.support_trigger is None
    assert [w['payload']['sampling_params']['top_k'] for w in wire][-2:] == [20, 20]


def test_saved_checkpoint_uses_actual_telemetry_then_generates_two_code_tokens_before_trigger():
    model, charges, wire = model_for([([7, 7], 'length', 1), ([8, 248069], 'stop', 1),
                                     ([9, 248046], 'stop', 2)], cap=1028)
    meta = telemetry([7]*1022)
    prior = model.prime_code_prefix([100], meta['output_token_logprobs'], meta['output_top_logprobs'])
    result = run(model, 80000, prior=prior)
    assert charges == [2, 2, 2] and len(result[0]) == 6
    check = audit_singleton_length_reply(wire, sample(result), reply_cap=1028, prior_meta=meta)
    assert check['consistent'] and check['trigger_at_reply_tokens'] == 1024
    assert wire[1]['payload']['input_ids'] == [100]+[7]*1024


def test_unknown_open_prefix_and_changed_context_cannot_invent_support_history():
    model, _, wire = model_for([])
    with pytest.raises(ValueError, match='actual support history'):
        run(model, 10, prior=[7]*1022)
    meta = telemetry([7]*1022)
    model.prime_code_prefix([100], meta['output_token_logprobs'], meta['output_top_logprobs'])
    with pytest.raises(ValueError, match='actual support history'):
        run(model, 10, context=[101], prior=[7]*1022)
    assert wire == []


def test_saved_code_prefix_cannot_cross_an_earlier_intervention():
    model, _, wire = model_for([])
    meta = telemetry([7]*1025)
    with pytest.raises(ValueError, match='beyond its first intervention'):
        model.prime_code_prefix([100], meta['output_token_logprobs'], meta['output_top_logprobs'])
    assert wire == []


def test_closed_body_resume_needs_no_thought_history_and_never_reopens_thinking():
    model, charges, wire = model_for([([9, 248046], 'stop', 2)], cap=8195)
    prior = [7]*8192+[248069]
    result = run(model, 80000, prior=prior)
    assert result[-1] and charges == [2]
    assert wire[0]['payload']['sampling_params']['top_k'] == 20
    assert 248069 not in wire[0]['payload']['sampling_params']['stop_token_ids']


def test_independent_audit_rejects_wrong_profile_lost_prefix_and_false_density():
    model, _, wire = model_for([([7]*1024, 'length', 1), ([8, 248069], 'stop', 1),
                                ([9, 248046], 'stop', 2)], cap=1028)
    published = sample(run(model, 1028))
    for mutation in ['profile', 'prefix', 'density']:
        changed, bad = copy.deepcopy(wire), copy.deepcopy(published)
        if mutation == 'profile':changed[1]['payload']['sampling_params']['top_k'] = 20
        elif mutation == 'prefix':changed[1]['payload']['input_ids'][-1] = 999
        else:bad['base_logprobs'][0] += .1
        assert not audit_singleton_length_reply(changed, bad, reply_cap=1028)['consistent']
