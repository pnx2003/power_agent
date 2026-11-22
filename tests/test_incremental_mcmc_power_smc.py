import asyncio
import random
import types

import pytest
from harbor.agents.terminus_2.terminus_2 import Command
from harbor.llms.base import LLMResponse
from harbor.llms.chat import Chat
from harbor.models.metric import UsageInfo
from research.sampling.power_sampling import _Usage

from power_agent.incremental_mcmc_power_smc import (
    ActionTurn,
    DualLogprobProposalLLM,
    IncrementalMCMCPowerSMC,
    MCMCState,
    stage_turn_index,
)


def test_prompt_budget_keeps_full_prompt_when_it_fits() -> None:
    prompt = list(range(11))
    fitted, removed = DualLogprobProposalLLM._fit_prompt_ids(
        prompt, context_limit=20, max_new_tokens=8, preserved_head_tokens=4
    )
    assert fitted == prompt
    assert removed == 0


def test_prompt_budget_preserves_task_head_and_recent_tail() -> None:
    prompt = list(range(30))
    fitted, removed = DualLogprobProposalLLM._fit_prompt_ids(
        prompt, context_limit=20, max_new_tokens=8, preserved_head_tokens=4
    )
    assert fitted == list(range(4)) + list(range(23, 30))
    assert removed == 19


def test_prompt_budget_stays_strictly_below_sglang_context_boundary() -> None:
    prompt = list(range(182144))
    fitted, removed = DualLogprobProposalLLM._fit_prompt_ids(
        prompt, context_limit=262144, max_new_tokens=80000
    )
    assert len(fitted) + 80000 == 262143
    assert removed == 1
    assert fitted[:8192] == prompt[:8192]
    assert fitted[-1] == prompt[-1]


@pytest.mark.parametrize('stopped,raw,status,content', [
    (False, 'unfinished thought with {"commands": []}', 'length', ''),
    (False, 'thought</think>{"commands": [', 'length', ''),
    (False, '{"commands": []}', 'length', ''),
    (True, 'unfinished thought', 'incomplete_reasoning', ''),
    (True, 'I could use {"commands": []}', 'incomplete_reasoning', ''),
    (True, 'thought</think>{"commands": []}<|im_end|>', 'complete', '{"commands": []}'),
    (True, '{"commands": []}<|im_end|>', 'complete', '{"commands": []}'),
    (True, '{"analysis":"done","plan":"inspect","commands":[{"keystrokes":"ls\\n","duration":1}]}<|im_end|>',
     'complete', '{"analysis":"done","plan":"inspect","commands":[{"keystrokes":"ls\\n","duration":1}]}'),
])
def test_generation_boundary_is_preserved_without_poisoning_action_history(stopped, raw, status, content):
    llm = object.__new__(DualLogprobProposalLLM)
    llm.model_name = 'test'
    llm.max_input_tokens = 100
    llm.max_tokens = 80
    llm.proposal_temperature = 0.5
    llm._rng = random.Random(1)
    llm.tokenizer = types.SimpleNamespace(
        encode=lambda *a, **k: types.SimpleNamespace(ids=[1, 2]),
        decode=lambda *a, **k: raw,
    )

    async def generate(prefix_ids, max_new_tokens, usage, temperature):
        assert max_new_tokens == 80
        assert temperature == 0.5
        usage.completion_tokens = 3
        return [3, 4, 5], [-0.1] * 3, [-0.2] * 3, stopped

    llm._generate_suffix_at_temperature = generate
    chat = Chat(llm)
    response = asyncio.run(chat.chat('task', seed=7))
    assert response.extra['generation_status'] == status
    assert response.extra['finish_reason'] == ('stop' if stopped else 'length')
    assert len(response.extra['dual_logprobs']['base_logprobs']) == 3
    assert chat.total_output_tokens == 3
    if status != 'complete':
        assert response.content == ''
        assert response.reasoning_content == raw
        assert chat.messages[-1]['content'] == ''
    else:
        assert response.content == content


def test_generation_temperature_can_differ_between_incumbent_and_proposal():
    llm = object.__new__(DualLogprobProposalLLM)
    llm.model_name = 'test'
    llm.max_input_tokens = 100
    llm.max_tokens = 80
    llm.proposal_temperature = 0.25
    llm._rng = random.Random(1)
    llm.tokenizer = types.SimpleNamespace(
        encode=lambda *a, **k: types.SimpleNamespace(ids=[1, 2]),
        decode=lambda *a, **k: '{"commands": []}',
    )
    seen = []

    async def generate(prefix_ids, max_new_tokens, usage, temperature):
        seen.append(temperature)
        return [3], [-0.1], [-0.2], True

    llm._generate_suffix_at_temperature = generate
    chat = Chat(llm)
    response = asyncio.run(chat.chat('task', seed=7, sampling_temperature=1.0))
    assert seen == [1.0]
    assert response.extra['dual_logprobs']['proposal_temperature'] == 1.0


def test_partial_action_continuation_preserves_prefix_and_charges_only_new_tokens():
    llm = object.__new__(DualLogprobProposalLLM)
    llm.model_name = 'test'
    llm.max_input_tokens = 100
    llm.max_tokens = 12
    llm._rng = random.Random(1)
    llm.tokenizer = types.SimpleNamespace(
        encode=lambda *a, **k: types.SimpleNamespace(ids=[10, 11]),
        decode=lambda ids, **k: 'thought</think>{"commands": []}<|im_end|>',
    )

    async def generate(prefix_ids, max_new_tokens, usage, temperature):
        assert prefix_ids == [10, 11, 20, 21]
        assert max_new_tokens == 3
        assert temperature == 0.5
        usage.prompt_tokens = 4
        usage.completion_tokens = 2
        return [22, 23], [-0.3, -0.4], [-0.5, -0.6], True

    llm._generate_suffix_at_temperature = generate
    response = asyncio.run(llm.continue_action_response(
        prompt='task', message_history=[], prefix_token_ids=[20, 21],
        prefix_proposal_logprobs=[-0.1, -0.2],
        prefix_base_logprobs=[-0.2, -0.3], max_new_tokens=3,
        sampling_temperature=0.5, seed=7,
    ))
    assert response.completion_token_ids == [20, 21, 22, 23]
    assert response.logprobs == [-0.1, -0.2, -0.3, -0.4]
    assert response.extra['dual_logprobs']['base_logprobs'] == [-0.2, -0.3, -0.5, -0.6]
    assert response.extra['generation_status'] == 'complete'
    assert response.usage.completion_tokens == 2
    assert response.prompt_token_ids == [10, 11, 20, 21]


def test_dual_logprob_falls_back_to_temperature_one_rescore():
    llm = object.__new__(DualLogprobProposalLLM)
    llm.sglang_dual_logprobs = True
    llm.stop_token_ids = []
    llm._rng = random.Random(1)
    calls = []

    async def post(payload):
        calls.append(payload)
        if len(calls) == 1:
            return {
                'output_ids': [7, 8],
                'meta_info': {
                    'output_token_logprobs': [[-0.1, 7], [-0.2, 8]],
                    # Stock SGLang returns the literal requested token -1.
                    'output_token_ids_logprobs': [
                        [[-50.0, -1]], [[-51.0, -1]],
                    ],
                    'finish_reason': {'type': 'length'},
                    'prompt_tokens': 3,
                    'completion_tokens': 2,
                },
            }
        return {
            'meta_info': {
                'input_token_logprobs': [
                    [-9.0, 3], [-0.3, 7], [-0.4, 8],
                ],
                'prompt_tokens': 5,
                'completion_tokens': 0,
            },
        }

    llm._post_generate = post
    usage = _Usage()
    ids, proposal, base, stopped = asyncio.run(
        llm._generate_suffix_at_temperature([1, 2, 3], 2, usage, 0.5)
    )

    assert ids == [7, 8]
    assert proposal == [-0.1, -0.2]
    assert base == [-0.3, -0.4]
    assert stopped is False
    assert usage.proposal_generation_requests == 1
    assert usage.base_score_requests == 1
    assert calls[1]['input_ids'] == [1, 2, 3, 7, 8]
    assert calls[1]['sampling_params'] == {
        'max_new_tokens': 0, 'temperature': 1.0,
    }


def test_stock_sglang_rescore_never_sends_token_id_query():
    llm = object.__new__(DualLogprobProposalLLM)
    llm.sglang_dual_logprobs = True
    llm.native_generated_token_query = False
    llm.stop_token_ids = []
    llm._rng = random.Random(1)
    calls = []

    async def post(payload):
        calls.append(payload)
        if len(calls) == 1:
            return {
                'output_ids': [7, 8],
                'meta_info': {
                    'output_token_logprobs': [[-0.1, 7], [-0.2, 8]],
                    'finish_reason': {'type': 'length'},
                    'prompt_tokens': 3,
                    'completion_tokens': 2,
                },
            }
        return {
            'meta_info': {
                'input_token_logprobs': [
                    [-9.0, 3], [-0.3, 7], [-0.4, 8],
                ],
                'prompt_tokens': 5,
                'completion_tokens': 0,
            },
        }

    llm._post_generate = post
    usage = _Usage()
    ids, proposal, base, stopped = asyncio.run(
        llm._generate_suffix_at_temperature([1, 2, 3], 2, usage, 0.5)
    )

    assert ids == [7, 8]
    assert proposal == [-0.1, -0.2]
    assert base == [-0.3, -0.4]
    assert stopped is False
    assert all('token_ids_logprob' not in payload for payload in calls)


def test_incomplete_reasoning_is_not_parsed_as_executable_json():
    agent = object.__new__(IncrementalMCMCPowerSMC)
    response = LLMResponse(content='', extra={
        'generation_status': 'length',
        'dual_logprobs': {'base_logprobs': [-0.2], 'proposal_logprobs': [-0.1]},
    })

    async def chat(*args, **kwargs):
        return response

    agent._parse = lambda _: pytest.fail('Incomplete thought reached the action parser')
    agent._score_mode = 'strict_full_score'
    item = asyncio.run(agent._propose_next_turn(types.SimpleNamespace(chat=chat), 'task', 7))
    assert item.commands == [] and not item.complete
    assert 'No commands were executed' in item.feedback


def make_turn(
    index: int,
    *,
    complete: bool = False,
    terminal: bool = False,
    score: float = -1.0,
    observation: str | None = None,
) -> ActionTurn:
    response = LLMResponse(
        content=f"response-{index}",
        model_name="test",
        usage=UsageInfo(
            prompt_tokens=1,
            completion_tokens=1,
            cache_tokens=0,
            cost_usd=0,
        ),
        completion_token_ids=[index + 1],
        logprobs=[score],
    )
    return ActionTurn(
        commands=[Command(f"cmd-{index}", 0.0)],
        complete=complete,
        feedback="",
        analysis="",
        plan="",
        response=response,
        base_logprobs=[score],
        proposal_logprobs=[score],
        observation=observation or f"observation-{index + 2}",
        terminal=terminal,
        pending_completion_after=complete,
    )


def make_handler_agent() -> IncrementalMCMCPowerSMC:
    agent = object.__new__(IncrementalMCMCPowerSMC)
    agent._block_size = 4
    agent._mcmc_steps = 1
    agent._fixed_alpha = 2.0
    agent._score_mode = "strict_full_score"
    agent._sampling_seed = 7
    agent._rng = random.Random(7)
    agent._environment = object()
    agent._stage = 0
    agent._turn_count = 0
    agent._diagnostics = []
    agent._accumulated_state = None
    agent._stage_start_index = 0
    agent._next_state_index = 0
    agent._expected_prompt = None
    agent._prompt_mismatches = 0
    agent._prompt_mismatch_details = []
    agent._branch_replay_mismatch_details = []
    agent._speculative_environment_calls = 0
    return agent


def test_stage_turn_index_extends_four_turn_blocks() -> None:
    assert [stage_turn_index(turn, 4) for turn in range(1, 13)] == [
        (0, 0), (0, 1), (0, 2), (0, 3),
        (1, 4), (1, 5), (1, 6), (1, 7),
        (2, 8), (2, 9), (2, 10), (2, 11),
    ]


@pytest.mark.parametrize("turn_count,block_size", [(0, 4), (1, 0), (-1, 4)])
def test_stage_turn_index_rejects_nonpositive_values(
    turn_count: int, block_size: int
) -> None:
    with pytest.raises(ValueError):
        stage_turn_index(turn_count, block_size)


def test_prompt_equivalence_ignores_only_trailing_blank_rows() -> None:
    equivalent = IncrementalMCMCPowerSMC._prompts_equivalent
    assert equivalent("output\n\n", "output\n\n\n")
    assert not equivalent("output ", "output")
    assert not equivalent("output\nchanged", "output\n")


def test_prompt_diff_reports_first_difference_after_normalization() -> None:
    diff = IncrementalMCMCPowerSMC._prompt_diff(
        "same-prefix expected same-tail\n\n",
        "same-prefix actual same-tail\n",
    )

    assert diff["expected_length"] == 30
    assert diff["actual_length"] == 28
    assert diff["common_prefix_length"] == len("same-prefix ")
    assert diff["common_suffix_length"] == len(" same-tail")
    assert "expected" in diff["expected_context"]
    assert "actual" in diff["actual_context"]


def test_handler_executes_successive_accumulated_blocks() -> None:
    agent = make_handler_agent()
    generated = 0

    async def optimize(self, chat, prompt, canonical_session):
        nonlocal generated
        previous = list(self._accumulated_state.turns) if self._accumulated_state else []
        self._stage_start_index = len(previous)
        block = [make_turn(generated + offset) for offset in range(self._block_size)]
        generated += len(block)
        turns = previous + block
        base, proposal = self._compute_state_score(turns)
        return MCMCState(turns, base, proposal), [], 0, 0

    agent._optimize_stage = types.MethodType(optimize, agent)
    chat = Chat(object())

    async def exercise():
        selected = []
        for turn in range(1, 13):
            result = await agent._handle_llm_interaction(
                chat, f"observation-{turn}", session=object()
            )
            selected.append(result[0][0].keystrokes)
        return selected

    assert asyncio.run(exercise()) == [f"cmd-{index}" for index in range(12)]
    assert [row["total_turns"] for row in agent._diagnostics] == [4, 8, 12]
    assert agent._prompt_mismatches == 0


def test_short_nonterminal_state_is_consumed_before_next_block() -> None:
    agent = make_handler_agent()
    generated = 0

    async def optimize(self, chat, prompt, canonical_session):
        nonlocal generated
        previous = list(self._accumulated_state.turns) if self._accumulated_state else []
        self._stage_start_index = len(previous)
        count = 1 if not previous else self._block_size
        block = [make_turn(generated + offset) for offset in range(count)]
        generated += count
        turns = previous + block
        base, proposal = self._compute_state_score(turns)
        return MCMCState(turns, base, proposal), [], 0, 0

    agent._optimize_stage = types.MethodType(optimize, agent)
    chat = Chat(object())

    async def exercise():
        selected = []
        for turn in range(1, 6):
            result = await agent._handle_llm_interaction(
                chat, f"observation-{turn}", session=object()
            )
            selected.append(result[0][0].keystrokes)
        return selected

    assert asyncio.run(exercise()) == [f"cmd-{index}" for index in range(5)]
    assert [row["total_turns"] for row in agent._diagnostics] == [1, 5]
    assert [row["stage_length"] for row in agent._diagnostics] == [1, 4]


def test_branch_suffix_uses_real_observation_for_each_next_turn() -> None:
    agent = object.__new__(IncrementalMCMCPowerSMC)
    proposed_prompts = []
    advanced = 0

    async def propose(self, chat, prompt, seed):
        proposed_prompts.append(prompt)
        return make_turn(len(proposed_prompts) - 1)

    async def advance(self, turn, session, pending_completion, **kwargs):
        nonlocal advanced
        advanced += 1
        observation = f"actual-observation-{advanced}"
        turn.observation = observation
        return observation, False, False

    agent._propose_next_turn = types.MethodType(propose, agent)
    agent._advance_turn_in_branch = types.MethodType(advance, agent)
    turns = asyncio.run(
        agent._sample_branch_suffix(
            Chat(object()), "initial", 10, 3, object(), False, []
        )
    )

    assert proposed_prompts == [
        "initial", "actual-observation-1", "actual-observation-2"
    ]
    assert [turn.observation for turn in turns] == [
        "actual-observation-1", "actual-observation-2", "actual-observation-3"
    ]


def test_completion_requires_selected_confirmation_turn() -> None:
    agent = object.__new__(IncrementalMCMCPowerSMC)
    agent._parser_name = "json"
    agent._limit_output_length = lambda output: output

    first_prompt, pending, terminal = agent._transition_after_turn(
        make_turn(0, complete=True), "shell-output", False
    )
    assert "Are you sure" in first_prompt
    assert pending is True
    assert terminal is False

    second_prompt, pending, terminal = agent._transition_after_turn(
        make_turn(1, complete=True), "shell-output", pending
    )
    assert second_prompt == "shell-output"
    assert pending is True
    assert terminal is True


def test_mcmc_terminal_proposal_truncates_but_keeps_reverse_support() -> None:
    agent = object.__new__(IncrementalMCMCPowerSMC)
    agent._fixed_alpha = 2.0
    agent._score_mode = "strict_full_score"
    agent._rng = random.Random(3)
    requested_counts = []

    current_turns = [make_turn(index, score=-10.0) for index in range(4)]
    current = agent._compute_state_score(current_turns)
    state = MCMCState(current_turns, current[0], current[1])

    async def replay(self, turns, chat, prompt, session, pending):
        return prompt, pending, False, 0

    async def sample(self, chat, prompt, seed, count, session, pending, responses):
        requested_counts.append(count)
        turn = make_turn(10, complete=True, terminal=True, score=-0.1)
        responses.append(turn.response)
        return [turn]

    agent._replay_prefix_in_branch = types.MethodType(replay, agent)
    agent._sample_branch_suffix = types.MethodType(sample, agent)
    updated, accepted, mismatches = asyncio.run(
        agent._mcmc_iteration(
            state, Chat(object()), "prompt", seed=11, fixed_prefix_len=0,
            sampled_responses=[], session=object(), pending_completion=True,
            stage_max_turns=4,
        )
    )

    assert accepted is True
    assert mismatches == 0
    assert updated.turns[-1].terminal is True
    assert len(updated.turns) < len(state.turns)
    assert requested_counts == [3]


def test_mcmc_rejects_nondeterministic_prefix_replay() -> None:
    agent = object.__new__(IncrementalMCMCPowerSMC)
    agent._fixed_alpha = 2.0
    agent._score_mode = "strict_full_score"
    agent._rng = random.Random(3)
    turns = [make_turn(index) for index in range(4)]
    scores = agent._compute_state_score(turns)
    state = MCMCState(turns, *scores)

    async def replay(self, turns, chat, prompt, session, pending):
        return "different", False, False, 1

    async def must_not_sample(*args, **kwargs):
        raise AssertionError("an inconsistent branch must not be sampled")

    agent._replay_prefix_in_branch = types.MethodType(replay, agent)
    agent._sample_branch_suffix = must_not_sample
    updated, accepted, mismatches = asyncio.run(
        agent._mcmc_iteration(
            state, Chat(object()), "prompt", seed=11, fixed_prefix_len=0,
            sampled_responses=[], session=object(), pending_completion=False,
            stage_max_turns=4,
        )
    )

    assert updated is state
    assert accepted is False
    assert mismatches == 1
