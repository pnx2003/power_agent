import asyncio
import copy
import json
import math
import random
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from harbor.agents.terminus_2.terminus_2 import Command, Terminus2
from harbor.agents.terminus_2.terminus_json_plain_parser import TerminusJSONPlainParser
from harbor.llms.base import LLMResponse
from harbor.llms.chat import Chat
from harbor.models.metric import UsageInfo

from power_agent import agent_power_research as research
from power_agent.artifact_mcmc_power import ArtifactMCMCPower
from power_agent.cumulative_mcmc_power import RecordedActionTurn


def make_response(
    index,
    *,
    base=(-0.2, -0.3, -1.5),
    proposal=(-0.4, -0.5, -0.6),
    complete=False,
    prompt_tokens=11,
    cache_tokens=2,
    cost=0.01,
):
    return LLMResponse(
        content=json.dumps({
            "analysis": f"analysis-{index}",
            "plan": f"plan-{index}",
            "commands": [{"keystrokes": f"command-{index}\n", "duration": 0.1}],
            "task_complete": complete,
        }),
        reasoning_content=f"reasoning-{index}",
        model_name="test",
        usage=UsageInfo(
            prompt_tokens=prompt_tokens,
            completion_tokens=len(base),
            cache_tokens=cache_tokens,
            cost_usd=cost,
        ),
        prompt_token_ids=[20 + index],
        completion_token_ids=[100 + index * 10 + offset for offset in range(len(base) - 1)]
        + [151645],
        logprobs=list(proposal),
        response_id=f"response-{index}",
        extra={"dual_logprobs": {
            "base_logprobs": list(base),
            "proposal_logprobs": list(proposal),
        }},
    )


def make_turn(response):
    return RecordedActionTurn(
        commands=[], complete=False, feedback="", analysis="", plan="",
        response=response,
        base_logprobs=response.extra["dual_logprobs"]["base_logprobs"],
        proposal_logprobs=response.extra["dual_logprobs"]["proposal_logprobs"],
    )


class QueuedModel:
    def __init__(self, responses, *, max_tokens=8, clock=None):
        self.responses = responses
        self.max_tokens = max_tokens
        self.clock = clock
        self.calls = []

    async def call(self, prompt, **kwargs):
        response = self.responses[len(self.calls)]
        self.calls.append({
            "prompt": prompt,
            "history": copy.deepcopy(kwargs["message_history"]),
            "seed": kwargs["seed"],
            "max_tokens": self.max_tokens,
            "previous_response_id": kwargs["previous_response_id"],
        })
        if self.clock is not None:
            self.clock.now += len(self.calls)
        return response


@pytest.fixture
def research_events(monkeypatch):
    events = []
    monkeypatch.setattr(
        research, "research_event",
        lambda agent, event, **values: events.append({"event": event, **values}),
    )
    return events


@pytest.fixture
def agent_factory(monkeypatch, research_events):
    def initialize_terminus(agent, *args, **kwargs):
        agent._parser = TerminusJSONPlainParser()
        agent._pending_completion = False
        agent._enable_summarize = kwargs.get("enable_summarize", True)
        agent._max_episodes = kwargs.get("max_turns", 20)

    monkeypatch.setattr(Terminus2, "__init__", initialize_terminus)

    def create(agent_class=research.AgentPowerResearch, **kwargs):
        return agent_class(**kwargs)

    return create


def test_sir_uses_summed_alpha_s_minus_q_and_samples_normalized_weights():
    turns = [
        make_turn(make_response(0, base=[math.log(0.5), math.log(0.25)],
                                proposal=[math.log(0.4), math.log(0.2)])),
        make_turn(make_response(1, base=[math.log(0.25)], proposal=[math.log(0.5)])),
        make_turn(make_response(2, base=[math.log(0.1), math.log(0.5), math.log(0.2)],
                                proposal=[math.log(0.2), math.log(0.25), math.log(0.2)])),
    ]
    rng = Mock()
    rng.choices.return_value = [1]

    selected, weights, log_weights = research.select_action(turns, 2.0, "sir", rng)

    unnormalized = [25 / 128, 1 / 8, 1 / 100]
    assert log_weights == pytest.approx([math.log(value) for value in unnormalized])
    assert weights == pytest.approx([value / sum(unnormalized) for value in unnormalized])
    assert selected == 1
    rng.choices.assert_called_once_with(range(3), weights=weights, k=1)


def test_normalized_weights_preserve_ratios_for_small_sequence_probabilities():
    weights = research.normalized_weights([-1000.0, -1001.0, -1002.0])
    denominator = 1 + math.exp(-1) + math.exp(-2)
    assert weights == pytest.approx([1 / denominator, math.exp(-1) / denominator,
                                     math.exp(-2) / denominator])


def test_uniform_ignores_native_and_proposal_scores():
    turns = [
        make_turn(make_response(0, base=[-1000.0], proposal=[-0.01])),
        make_turn(make_response(1, base=[-0.01], proposal=[-1000.0])),
        make_turn(make_response(2, base=[-1.0], proposal=[-1.0])),
    ]
    rng = Mock()
    rng.choices.return_value = [0]

    selected, weights, log_weights = research.select_action(turns, 3.0, "uniform", rng)

    assert selected == 0
    assert log_weights == [0.0, 0.0, 0.0]
    assert weights == pytest.approx([1 / 3] * 3)
    rng.choices.assert_called_once_with(range(3), weights=weights, k=1)


@pytest.mark.parametrize("selection", ["sir", "uniform"])
def test_k1_matches_an_ordinary_chat_call(agent_factory, research_events, selection):
    response = make_response(0)
    agent = agent_factory(candidate_count=1, selection=selection, sampling_seed=13)
    ordinary_chat = Chat(QueuedModel([response]), interleaved_thinking=True)
    research_chat = Chat(QueuedModel([response]), interleaved_thinking=True)

    ordinary_response = asyncio.run(ordinary_chat.chat("observation", seed=13))
    result = asyncio.run(agent._handle_llm_interaction(research_chat, "observation"))

    assert result[-1] is ordinary_response
    assert research_chat._messages == ordinary_chat._messages
    assert research_chat._completion_token_ids_list == ordinary_chat._completion_token_ids_list
    assert research_chat._logprobs_list == ordinary_chat._logprobs_list
    assert research_chat._cumulative_input_tokens == ordinary_chat._cumulative_input_tokens
    assert research_chat._cumulative_output_tokens == ordinary_chat._cumulative_output_tokens
    assert research_chat._cumulative_cache_tokens == ordinary_chat._cumulative_cache_tokens
    assert research_chat._cumulative_cost == ordinary_chat._cumulative_cost
    assert research_chat._model.calls == ordinary_chat._model.calls
    assert agent._research_budget.calls == 1
    assert not agent._enable_summarize
    assert research_events[-1]["weights"] == [1.0]
    assert research_events[-1]["ess"] == 1.0


def test_generation_scores_both_distributions_through_the_stop_token(
    agent_factory, research_events,
):
    response = make_response(0, base=[-0.1, -0.2, -7.0], proposal=[-0.4, -0.5, -3.0])
    agent = agent_factory()

    turn = asyncio.run(research.generate_research_turn(
        agent, Chat(QueuedModel([response])), "observation", 17,
    ))

    assert turn.response is response
    assert turn.base_logprobs == [-0.1, -0.2, -7.0]
    assert turn.proposal_logprobs == [-0.4, -0.5, -3.0]
    assert turn.sample_id == 1
    assert turn.input_prompt == "observation"
    assert turn.seed == 17
    assert research.select_action([turn], 2.0, "sir", random.Random(0))[2] == pytest.approx(
        [-10.7]
    )
    sample = research_events[-1]
    assert sample["token_ids"] == [100, 101, 151645]
    assert sample["base_logprobs"] == turn.base_logprobs
    assert sample["proposal_logprobs"] == turn.proposal_logprobs
    assert sample["base_score"] == pytest.approx(-7.3)
    assert sample["proposal_score"] == pytest.approx(-3.9)
    assert sample["output_tokens"] == 3


@pytest.mark.parametrize("missing_score", ["base_logprobs", "proposal_logprobs"])
def test_response_scores_reject_missing_stop_token_score(missing_score):
    response = make_response(0)
    response.extra["dual_logprobs"][missing_score].pop()

    with pytest.raises(ValueError, match="including stop tokens"):
        research.response_scores(response)


def test_all_candidates_are_charged_but_final_scores_only_use_the_selection(
    agent_factory, research_events, monkeypatch,
):
    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(research, "time", SimpleNamespace(monotonic=lambda: clock.now))
    responses = [
        make_response(0, prompt_tokens=11, cache_tokens=2, cost=0.01),
        make_response(1, base=[-0.3, -2.0], proposal=[-0.2, -1.0],
                      prompt_tokens=17, cache_tokens=3, cost=0.02),
        make_response(2, base=[-0.1] * 4, proposal=[-0.2] * 4,
                      prompt_tokens=23, cache_tokens=5, cost=0.04),
    ]
    agent = agent_factory(candidate_count=3)
    budget = agent._research_budget
    budget.started = clock.now
    agent._research_run_started = clock.now
    budget.input_tokens, budget.output_tokens, budget.calls = 13, 7, 2
    budget.model_seconds = 0.5
    agent._selection_rng = Mock(choices=Mock(return_value=[1]))
    chat = Chat(QueuedModel(responses, clock=clock))
    chat._cumulative_input_tokens, chat._cumulative_output_tokens = 13, 7
    chat._cumulative_cache_tokens, chat._cumulative_cost = 1, 0.5

    asyncio.run(agent._handle_llm_interaction(chat, "observation"))
    context = SimpleNamespace(metadata={"existing": "preserved"})
    research.finish_research(agent, context, "max_turns_or_session_ended")

    assert budget.input_tokens == chat._cumulative_input_tokens == context.n_input_tokens == 64
    assert budget.output_tokens == chat._cumulative_output_tokens == context.n_output_tokens == 16
    assert budget.calls == 5
    assert budget.model_seconds == pytest.approx(6.5)
    assert chat._cumulative_cache_tokens == 11
    assert chat._cumulative_cost == pytest.approx(0.57)
    assert agent._research_responses == responses
    assert agent._research_selected == [responses[1]]
    assert [event["seconds"] for event in research_events if event["event"] == "sample"] == [1, 2, 3]
    details = context.metadata["agent_power_research"]
    assert context.metadata["existing"] == "preserved"
    assert details["model_calls"] == 5
    assert details["model_seconds"] == pytest.approx(6.5)
    assert details["selected_base_score"] == pytest.approx(-2.3)
    assert details["selected_scored_tokens"] == 2
    assert details["selected_mean_base_score"] == pytest.approx(-1.15)


@pytest.mark.parametrize("pending_completion", [False, True])
@pytest.mark.parametrize("selected_complete", [False, True])
def test_only_selected_candidate_is_committed_and_completion_flags_are_isolated(
    agent_factory, research_events, pending_completion, selected_complete,
):
    responses = [
        make_response(0, complete=not selected_complete),
        make_response(1, complete=selected_complete),
        make_response(2, complete=not selected_complete),
    ]
    agent = agent_factory(candidate_count=3)
    agent._pending_completion = pending_completion
    agent._research_stop_reason = "running"
    agent._selection_rng = Mock(choices=Mock(return_value=[1]))
    agent._execute_commands = AsyncMock()
    model = QueuedModel(responses)
    chat = Chat(model, interleaved_thinking=True)
    previous = make_response(9)
    history = [{"role": "user", "content": "previous observation"},
               {"role": "assistant", "content": previous.content}]
    chat._messages = copy.deepcopy(history)
    chat._accumulate_rollout_details(previous)
    chat._last_response_id = previous.response_id

    result = asyncio.run(agent._handle_llm_interaction(chat, "new observation", session=object()))

    assert result == ([Command("command-1\n", 0.1)], selected_complete, "",
                      "analysis-1", "plan-1", responses[1])
    assert [call["history"] for call in model.calls] == [history] * 3
    assert [call["prompt"] for call in model.calls] == ["new observation"] * 3
    assert [call["previous_response_id"] for call in model.calls] == [None] * 3
    assert chat._messages == history + [
        {"role": "user", "content": "new observation"},
        {"role": "assistant", "content": responses[1].content,
         "reasoning_content": responses[1].reasoning_content},
    ]
    assert chat._prompt_token_ids_list == [previous.prompt_token_ids, responses[1].prompt_token_ids]
    assert chat._completion_token_ids_list == [previous.completion_token_ids,
                                                responses[1].completion_token_ids]
    assert chat._logprobs_list == [previous.logprobs, responses[1].logprobs]
    assert chat._extra_list == [previous.extra, responses[1].extra]
    assert chat._last_response_id is None
    assert agent._pending_completion is pending_completion
    assert agent._research_stop_reason == (
        "terminal" if pending_completion and selected_complete else "running"
    )
    assert agent._research_selected == [responses[1]]
    assert research_events[-1]["candidate_ids"] == [1, 2, 3]
    assert research_events[-1]["selected_sample_id"] == 2
    agent._execute_commands.assert_not_awaited()


def test_token_budget_tail_reduces_candidate_pool_to_k1(agent_factory, research_events):
    responses = [make_response(index, base=[-0.2, -0.5], proposal=[-0.3, -0.4])
                 for index in range(4)]
    agent = agent_factory(candidate_count=3, max_total_tokens=8, sampling_seed=7)
    agent._selection_rng = Mock(choices=Mock(side_effect=[[1], [0]]))
    model = QueuedModel(responses, max_tokens=4)
    chat = Chat(model)

    first = asyncio.run(agent._handle_llm_interaction(chat, "first observation"))
    second = asyncio.run(agent._handle_llm_interaction(chat, "second observation"))

    assert first[-1] is responses[1]
    assert second[-1] is responses[3]
    assert [call["max_tokens"] for call in model.calls] == [4, 4, 4, 2]
    assert [call["seed"] for call in model.calls] == [7, 8, 9, 1016]
    assert model.max_tokens == 4
    assert agent._research_budget.output_tokens == chat._cumulative_output_tokens == 8
    assert agent._research_budget.calls == 4
    selections = [event for event in research_events if event["event"] == "selection"]
    assert [event["requested_candidates"] for event in selections] == [3, 3]
    assert [event["actual_candidates"] for event in selections] == [3, 1]
    assert selections[-1]["candidate_ids"] == [4]
    assert selections[-1]["selected_sample_id"] == 4
    assert selections[-1]["weights"] == [1.0]
    assert selections[-1]["ess"] == 1.0
    samples = [event for event in research_events if event["event"] == "sample"]
    assert samples[-1]["configured_output_cap"] == 4
    assert samples[-1]["requested_output_cap"] == 2
    assert samples[-1]["at_output_limit"] is True
    history = copy.deepcopy(chat._messages)

    with pytest.raises(research.BudgetExhausted, match="output_token_budget"):
        asyncio.run(agent._handle_llm_interaction(chat, "no remaining tokens"))

    assert len(model.calls) == 4
    assert chat._messages == history
    assert agent._research_turn_index == 2


@pytest.mark.parametrize("budget_scope", [None, "agent", "environment"])
def test_budget_scope_accounts_for_startup_and_uses_remaining_loop_timeout(
    agent_factory, research_events, monkeypatch, budget_scope,
):
    options = {} if budget_scope is None else {"budget_scope": budget_scope}
    agent = agent_factory(sampling_budget_sec=60, **options)
    initialized_at = agent._research_budget.started
    clock = SimpleNamespace(now=initialized_at + 20)
    monkeypatch.setattr(research, "time", SimpleNamespace(monotonic=lambda: clock.now))
    context = SimpleNamespace(metadata={})
    environment = object()
    chat = Chat(object())
    timeouts = []
    original_timeout = asyncio.timeout

    def record_timeout(seconds):
        timeouts.append(seconds)
        return original_timeout(seconds)

    async def parent_run(self, instruction, actual_environment, actual_context):
        assert instruction == "task"
        assert actual_environment is environment
        assert actual_context is context
        clock.now += 7
        await self._run_agent_loop("observation", chat, instruction)

    async def parent_loop(self, initial_prompt, actual_chat, original_instruction):
        assert self is agent
        assert initial_prompt == "observation"
        assert actual_chat is chat
        assert original_instruction == "task"
        clock.now += 3

    monkeypatch.setattr(asyncio, "timeout", record_timeout)
    monkeypatch.setattr(Terminus2, "run", parent_run)
    monkeypatch.setattr(Terminus2, "_run_agent_loop", parent_loop)

    asyncio.run(agent.run("task", environment, context))

    environment_seconds = 20 if budget_scope == "environment" else 0
    assert timeouts == pytest.approx([53 - environment_seconds])
    assert agent._research_budget.started == pytest.approx(
        initialized_at + 20 - environment_seconds
    )
    assert agent._research_budget.remaining_seconds() == pytest.approx(50 - environment_seconds)
    details = context.metadata["agent_power_research"]
    assert details["budget_scope"] == (budget_scope or "agent")
    assert details["environment_pre_agent_seconds"] == pytest.approx(environment_seconds)
    assert details["budget_elapsed_seconds"] == pytest.approx(10 + environment_seconds)
    assert details["agent_seconds"] == pytest.approx(10)
    assert details["stop_reason"] == "max_turns_or_session_ended"
    assert research_events == [{"event": "finished", **details}]


def test_cancelled_generation_records_unknown_partial_and_preserves_cancellation(
    agent_factory, research_events, monkeypatch,
):
    agent = agent_factory(max_total_tokens=5)
    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(research, "time", SimpleNamespace(monotonic=lambda: clock.now))
    budget = agent._research_budget
    budget.started = clock.now
    budget.input_tokens, budget.output_tokens, budget.calls = 9, 3, 2
    model = SimpleNamespace(max_tokens=8)

    async def cancel_in_flight_request():
        request_started = asyncio.Event()

        async def call(**kwargs):
            assert model.max_tokens == 2
            request_started.set()
            await asyncio.Event().wait()

        model.call = call
        task = asyncio.create_task(research.generate_research_turn(
            agent, Chat(model), "observation", 31,
        ))
        await request_started.wait()
        clock.now += 1.5
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(cancel_in_flight_request())

    assert model.max_tokens == 8
    assert budget.calls == 3
    assert budget.input_tokens == 9
    assert budget.output_tokens == 3
    assert budget.model_seconds == pytest.approx(1.5)
    assert budget.unmeasured_generation_calls == 1
    assert agent._research_responses == []
    assert agent._research_sample_serial == 0
    assert len(research_events) == 1
    interrupted = research_events[0]
    assert interrupted["seed"] == 31
    assert interrupted["error_type"] == "CancelledError"
    assert interrupted["seconds"] == pytest.approx(1.5)
    assert interrupted["partial_output_tokens_unknown"] is True
    assert interrupted["event"] == "generation_error"


def test_artifact_wrapper_keeps_parent_configuration_and_sampling_kernel(agent_factory):
    options = dict(block_size=3, mcmc_steps=4, fixed_alpha=1.7, proposal_temperature=0.6,
                   sampling_seed=19, sampling_budget_sec=45, max_turns=13)
    parent = agent_factory(ArtifactMCMCPower, **options)
    wrapped = agent_factory(research.BudgetedArtifactMCMC, max_total_tokens=37, **options)

    for attribute in ("_block_size", "_mcmc_steps", "_fixed_alpha", "_proposal_temperature",
                      "_sampling_seed", "_sampling_budget_sec", "_max_episodes", "_score_mode",
                      "_enable_summarize"):
        assert getattr(wrapped, attribute) == getattr(parent, attribute)
    assert wrapped._rng.getstate() == parent._rng.getstate()
    for method in ("_sample_cumulative", "_run_agent_loop", "_handle_llm_interaction",
                   "_transition_after_turn", "_cut_points"):
        assert getattr(research.BudgetedArtifactMCMC, method) is getattr(ArtifactMCMCPower, method)
    assert wrapped.name() == parent.name()
    assert wrapped.version() == parent.version()
    assert wrapped._research_budget.output_limit == 37
    assert wrapped._research_budget.wall_limit_sec == 45


def test_artifact_wrapper_proposals_match_parent_without_budget_pressure(
    agent_factory, research_events,
):
    parent = agent_factory(ArtifactMCMCPower)
    parent._sample_serial = 0
    wrapped = agent_factory(research.BudgetedArtifactMCMC)
    responses = [make_response(0), make_response(1, complete=True)]
    parent_chat = Chat(QueuedModel(responses), interleaved_thinking=True)
    wrapped_chat = Chat(QueuedModel(responses), interleaved_thinking=True)

    for index in range(2):
        expected = asyncio.run(parent._propose_next_turn(parent_chat, f"observation-{index}", index))
        actual = asyncio.run(wrapped._propose_next_turn(wrapped_chat, f"observation-{index}", index))
        assert actual == expected

    assert wrapped_chat._messages == parent_chat._messages
    assert wrapped_chat._model.calls == parent_chat._model.calls
    assert wrapped_chat._completion_token_ids_list == parent_chat._completion_token_ids_list
    assert wrapped_chat._cumulative_input_tokens == parent_chat._cumulative_input_tokens
    assert wrapped_chat._cumulative_output_tokens == parent_chat._cumulative_output_tokens
    assert wrapped._research_budget.calls == 2
    assert wrapped._research_responses == responses
    assert [event["sample_id"] for event in research_events] == [1, 2]


@pytest.mark.parametrize("method,event", [
    ("_execute_turn_commands", "tool_execution"),
    ("_save_checkpoint", "checkpoint_save_timing"),
    ("_fork_checkpoint", "checkpoint_load_timing"),
])
@pytest.mark.parametrize("fails", [False, True])
def test_artifact_timing_wrappers_preserve_parent_results_side_effects_and_errors(
    agent_factory, research_events, monkeypatch, method, event, fails,
):
    agent = agent_factory(research.BudgetedArtifactMCMC)
    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(research, "time", SimpleNamespace(monotonic=lambda: clock.now))
    arguments = {
        "_execute_turn_commands": ([Command("selected command\n", 0.1)], object()),
        "_save_checkpoint": (object(), 1, object(), 17),
        "_fork_checkpoint": (object(), 1, object(), "task-hostname"),
    }[method]
    result = object()
    error = RuntimeError("parent operation failed")
    calls = []

    async def parent_operation(self, *args):
        calls.append((self, args))
        self.parent_effect = result
        clock.now += 1.25
        if fails:
            raise error
        return result

    monkeypatch.setattr(ArtifactMCMCPower, method, parent_operation)

    if fails:
        with pytest.raises(RuntimeError) as caught:
            asyncio.run(getattr(agent, method)(*arguments))
        assert caught.value is error
    else:
        assert asyncio.run(getattr(agent, method)(*arguments)) is result

    assert calls == [(agent, arguments)]
    assert agent.parent_effect is result
    expected_event = {"event": event, "seconds": 1.25}
    if method == "_execute_turn_commands":
        expected_event.update(command_count=1, commands=["selected command\n"])
    assert research_events == [expected_event]


@pytest.mark.parametrize("budget_scope", ["agent", "environment"])
@pytest.mark.parametrize("fails", [False, True])
def test_artifact_run_wrapper_keeps_retained_selection_metadata_and_parent_errors(
    agent_factory, research_events, monkeypatch, fails, budget_scope,
):
    agent = agent_factory(research.BudgetedArtifactMCMC, budget_scope=budget_scope,
                          sampling_budget_sec=60)
    agent._research_budget.started = 180.0
    clock = SimpleNamespace(now=200.0)
    monkeypatch.setattr(research, "time", SimpleNamespace(monotonic=lambda: clock.now))
    context = SimpleNamespace(metadata={"existing": "preserved"})
    environment = object()
    responses = [make_response(0), make_response(1)]
    error = RuntimeError("parent run failed")

    async def parent_run(self, instruction, actual_environment, actual_context):
        assert self is agent
        assert instruction == "task"
        assert actual_environment is environment
        assert actual_context is context
        assert self._research_budget.started == (180.0 if budget_scope == "environment" else 200.0)
        assert self._sampling_budget_sec == (40.0 if budget_scope == "environment" else 60.0)
        self._research_responses = responses
        self._retained = SimpleNamespace(turns=[make_turn(responses[1])])
        self._stop_reason = "output_token_budget"
        self._research_budget.input_tokens = 22
        self._research_budget.output_tokens = 6
        self._research_budget.calls = 2
        context.metadata["cumulative_mcmc_power"] = {"parent_result": "preserved"}
        clock.now += 4.0
        if fails:
            raise error

    monkeypatch.setattr(ArtifactMCMCPower, "run", parent_run)

    if fails:
        with pytest.raises(RuntimeError) as caught:
            asyncio.run(agent.run("task", environment, context))
        assert caught.value is error
    else:
        assert asyncio.run(agent.run("task", environment, context)) is None

    assert agent._research_selected == [responses[1]]
    assert context.n_input_tokens == 22
    assert context.n_output_tokens == 6
    assert context.metadata["existing"] == "preserved"
    assert context.metadata["cumulative_mcmc_power"] == {"parent_result": "preserved"}
    details = context.metadata["agent_power_research"]
    assert details["stop_reason"] == "output_token_budget"
    assert details["model_calls"] == 2
    assert details["agent_seconds"] == 4.0
    assert details["budget_scope"] == budget_scope
    assert details["environment_pre_agent_seconds"] == (20.0 if budget_scope == "environment" else 0.0)
    assert details["budget_elapsed_seconds"] == (24.0 if budget_scope == "environment" else 4.0)
    assert details["selected_base_score"] == pytest.approx(-2.0)
    assert details["selected_scored_tokens"] == 3
    assert research_events == [{"event": "finished", **details}]
