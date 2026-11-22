from __future__ import annotations

import asyncio
import math
import json
import random

import pytest

from power_agent.automationbench_power import CompletionSample, TrajectoryTurn, ProtocolError
from power_agent.automationbench_token_power import (
    ExactTokenAutomationBenchPowerRunner,
    PartialResponse,
    TokenTrajectory,
    token_log_acceptance_ratio,
    token_cut_probability,
)


def turn(ids, world):
    return TrajectoryTurn(
        response_text="response",
        token_ids=ids,
        base_logprobs=[-1.0] * len(ids),
        proposal_logprobs=[-0.5] * len(ids),
        assistant_message={"role": "assistant", "content": "response"},
        tool_messages=[],
        tool_calls=[],
        terminal=False,
        seed=1,
        world_after=world,
    )


def test_cut_inside_turn_preserves_exact_tokens_and_prior_world_checkpoint():
    first = turn([1, 2], {"count": 1})
    second = turn([3, 4, 5], {"count": 2})
    prefix = TokenTrajectory([first, second]).cut(4)
    assert prefix.turns == [first]
    assert prefix.partial.token_ids == [3, 4]
    assert prefix.partial.base_logprobs == [-1.0, -1.0]
    assert prefix.turns[-1].world_after == {"count": 1}
    assert prefix.token_count == 4


def test_mh_ratio_uses_token_cut_cardinalities():
    current = TokenTrajectory(partial=PartialResponse(
        token_ids=[1, 2], base_logprobs=[-1.0, -2.0], proposal_logprobs=[-0.5, -0.5]
    ))
    proposed = TokenTrajectory(partial=PartialResponse(
        token_ids=[3, 4, 5], base_logprobs=[-1.0, -1.0, -1.0],
        proposal_logprobs=[-0.2, -0.2, -0.2]
    ))
    expected = current.proposal_score - proposed.proposal_score + math.log(2) - math.log(3)
    assert token_log_acceptance_ratio(current, proposed, 2.0) == pytest.approx(expected)


def test_recent_cut_probabilities_have_full_support_and_correct_reverse_term():
    current = TokenTrajectory(partial=PartialResponse(
        token_ids=list(range(10)), base_logprobs=[-1.0] * 10,
        proposal_logprobs=[-0.5] * 10,
    ))
    proposed = TokenTrajectory(partial=PartialResponse(
        token_ids=list(range(12)), base_logprobs=[-1.0] * 12,
        proposal_logprobs=[-0.5] * 12,
    ))
    window, global_probability = 4, 0.125
    for length in (10, 12):
        probabilities = [token_cut_probability(i, length, window, global_probability)
                         for i in range(length)]
        assert all(p > 0 for p in probabilities)
        assert sum(probabilities) == pytest.approx(1.0)
    cut = 8
    forward = token_cut_probability(cut, 10, window, global_probability)
    reverse = token_cut_probability(cut, 12, window, global_probability)
    ratio = token_log_acceptance_ratio(
        current, proposed, 2.0,
        forward_cut_probability=forward, reverse_cut_probability=reverse,
    )
    assert ratio == pytest.approx(
        2.0 * (proposed.base_score - current.base_score)
        + current.proposal_score - proposed.proposal_score
        + math.log(reverse) - math.log(forward)
    )


def test_default_cut_draw_keeps_existing_uniform_rng_sequence():
    runner = object.__new__(ExactTokenAutomationBenchPowerRunner)
    runner.exact_cut_window = 0
    runner.exact_global_cut_probability = 1.0
    expected_rng = random.Random(17)
    actual_rng = random.Random(17)
    for length in (10, 20, 30, 40):
        cut, probability = runner._draw_cut(actual_rng, length)
        assert cut == expected_rng.randrange(length)
        assert probability == pytest.approx(1 / length)


class ScriptedSampler:
    def __init__(self):
        self.calls = []

    async def sample(self, messages, tool_schemas, *, seed, partial_token_ids=None, max_new_tokens=None):
        partial = list(partial_token_ids or [])
        self.calls.append((partial, max_new_tokens))
        ids = [11, 12, 13][len(partial):][:max_new_tokens]
        return CompletionSample(
            raw_text="segment", token_ids=ids,
            base_logprobs=[-1.0] * len(ids),
            proposal_logprobs=[-0.7] * len(ids),
            stopped=len(partial) + len(ids) == 3,
            prompt_tokens=10 + len(partial), generation_tokens=len(ids),
            model_requests=2, proposal_seconds=0.1, scoring_seconds=0.1,
        )

    def decode(self, ids):
        assert ids == [11, 12, 13]
        return (
            "<tool_call>\n<function=api_fetch>\n"
            "<parameter=method>\nGET\n</parameter>\n"
            "</function>\n</tool_call><|im_end|>"
        )


def test_partial_turn_only_executes_tool_after_completion_and_can_branch():
    sampler = ScriptedSampler()

    def api_fetch(*, world, method):
        assert method == "GET"
        world["count"] += 1
        return "ok"

    runner = ExactTokenAutomationBenchPowerRunner(
        sampler=sampler, world_type=dict, api_functions={"api_fetch": api_fetch},
        tool_schemas=[{"type": "function", "function": {
            "name": "api_fetch", "parameters": {"type": "object", "properties": {
                "method": {"type": "string"}}}}}],
        partial_credit=lambda state: 0.0,
        task_completed_correctly=lambda state: False,
        system_prompt="system", block_size=2, block_count=2, mcmc_steps=1,
        alpha=2.0, max_steps=5, max_output_tokens=10, seed=1,
    )
    root_world = {"count": 0}

    async def check():
        first, _ = await runner._extend(
            TokenTrajectory(), root_messages=[{"role": "user", "content": "task"}],
            root_world=root_world, horizon=2, task_index=0, stage=1, proposal=0,
        )
        assert first.turns == []
        assert first.partial.token_ids == [11, 12]
        assert root_world == {"count": 0}
        complete, _ = await runner._extend(
            first, root_messages=[{"role": "user", "content": "task"}],
            root_world=root_world, horizon=3, task_index=0, stage=2, proposal=0,
        )
        assert complete.turns[0].world_after == {"count": 1}
        assert root_world == {"count": 0}
        branch, _ = await runner._extend(
            complete.cut(1), root_messages=[{"role": "user", "content": "task"}],
            root_world=root_world, horizon=3, task_index=0, stage=2, proposal=1,
        )
        assert branch.turns[0].world_after == {"count": 1}
        assert complete.turns[0].world_after == {"count": 1}
        assert root_world == {"count": 0}
        assert sampler.calls == [([], 2), ([11, 12], 1), ([11], 2)]

    asyncio.run(check())


class LongResponseSampler:
    """One 41-token response; hundreds of proposal calls still form one turn."""
    async def sample(self, messages, tool_schemas, *, seed, partial_token_ids=None, max_new_tokens=None):
        size = len(partial_token_ids or [])
        ids = list(range(size, min(41, size + max_new_tokens)))
        return CompletionSample(raw_text='segment', token_ids=ids,
            base_logprobs=[-1.] * len(ids), proposal_logprobs=[-.7] * len(ids),
            stopped=size + len(ids) == 41, prompt_tokens=10,
            generation_tokens=len(ids), model_requests=1,
            proposal_seconds=0., scoring_seconds=0.)

    def decode(self, ids):
        return 'done' if len(ids) == 41 else 'partial'


@pytest.mark.parametrize('block_count', [None, 0, 40])
def test_unbounded_stages_cross_old_limit_and_proposals_do_not_consume_turn_budget(tmp_path, block_count):
    runner = ExactTokenAutomationBenchPowerRunner(
        sampler=LongResponseSampler(), world_type=dict, api_functions={}, tool_schemas=[],
        partial_credit=lambda state: 0., task_completed_correctly=lambda state: False,
        system_prompt='system', block_size=1, block_count=block_count,
        mcmc_steps=4, alpha=2., max_steps=1, max_output_tokens=100, seed=1)
    runner._new_world = lambda info: ({}, {}, info)
    result = asyncio.run(runner.run_task(
        {'info': {'task_name': 'budget-probe'}, 'prompt': [{'role':'user','content':'task'}]},
        task_index=0, trace_path=tmp_path/'trace.json', event_path=tmp_path/'events.jsonl'))
    assert result['status'] == 'success'
    expected_stages = 40 if block_count == 40 else 41
    assert result['sampling_stages'] == expected_stages
    assert result['mcmc_attempts'] == 4 * expected_stages
    assert result['steps'] == (0 if block_count == 40 else 1)
    assert result['trajectory_terminal'] is (block_count != 40)
    assert result['termination_reason'] == ('block_limit' if block_count == 40 else 'natural_terminal')
    trace = json.loads((tmp_path/'trace.json').read_text())
    assert trace['sampling']['block_count'] == (40 if block_count == 40 else None)


def test_tool_turn_at_step_limit_is_not_natural_terminal():
    sampler = ScriptedSampler()
    runner = ExactTokenAutomationBenchPowerRunner(
        sampler=sampler, world_type=dict,
        api_functions={'api_fetch': lambda **kwargs: 'ok'}, tool_schemas=[],
        partial_credit=lambda state: 0., task_completed_correctly=lambda state: False,
        system_prompt='system', block_size=1024, block_count=None,
        mcmc_steps=4, alpha=2., max_steps=50, max_output_tokens=80000, seed=1)
    partial = PartialResponse(token_ids=[11,12,13], base_logprobs=[-1.]*3,
                              proposal_logprobs=[-.7]*3, segment_seeds=[1])
    completed = runner._completed_turn(partial, {}, 49)
    assert len(completed.tool_calls) == 1
    assert not completed.terminal


def test_malformed_call_does_not_finish_or_execute_partial_batch():
    sampler = ScriptedSampler()
    good = sampler.decode([11, 12, 13]).replace('<|im_end|>', '')
    sampler.decode = lambda ids: good + (
        '<tool_call><function=api_fetch><arg_key>method</arg_key>'
        '<arg_value>GET</arg_value></function></tool_call><|im_end|>')
    executed = []
    runner = ExactTokenAutomationBenchPowerRunner(
        sampler=sampler, world_type=dict,
        api_functions={'api_fetch': lambda **kwargs: executed.append(kwargs)},
        tool_schemas=[], partial_credit=lambda state: 0.,
        task_completed_correctly=lambda state: False, system_prompt='system',
        block_size=1024, block_count=None, mcmc_steps=4, alpha=2.,
        max_steps=50, max_output_tokens=80000, seed=1)
    partial = PartialResponse(token_ids=[11,12,13], base_logprobs=[-1.]*3,
                              proposal_logprobs=[-.7]*3, segment_seeds=[1])
    with pytest.raises(ProtocolError):
        runner._completed_turn(partial, {}, 0)
    assert executed == []
