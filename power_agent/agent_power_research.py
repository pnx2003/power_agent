"""Selection-before-execution controls for finite-pool action power sampling."""

from __future__ import annotations

import asyncio
import json
import math
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

from harbor.agents.terminus_2.terminus_2 import Terminus2
from harbor.llms.base import LLMResponse
from harbor.models.metric import UsageInfo
from research.agents.public_prefix_branch_smc_20260830 import (
    _charge_response_usage,
    _clone_chat,
)

from power_agent.cumulative_mcmc_power import RecordedActionTurn
from power_agent.artifact_mcmc_power import ArtifactMCMCPower
from power_agent.incremental_mcmc_power_smc import IncrementalMCMCPowerSMC


class BudgetExhausted(RuntimeError):
    pass


@dataclass
class ResearchBudget:
    output_limit: int
    wall_limit_sec: float
    started: float = field(default_factory=time.monotonic)
    output_tokens: int = 0
    input_tokens: int = 0
    model_seconds: float = 0.0
    calls: int = 0
    unmeasured_generation_calls: int = 0

    def remaining_seconds(self):
        return self.wall_limit_sec - (time.monotonic() - self.started)

    def check(self):
        if self.output_tokens >= self.output_limit:
            raise BudgetExhausted("output_token_budget")
        if self.remaining_seconds() <= 0:
            raise BudgetExhausted("wall_budget_at_request_boundary")


def normalized_weights(log_weights):
    maximum = max(log_weights)
    weights = [math.exp(value - maximum) for value in log_weights]
    total = math.fsum(weights)
    return [value / total for value in weights]


def select_action(turns, alpha, selection, rng):
    if selection == "sir":
        log_weights = [
            alpha * math.fsum(turn.base_logprobs) - math.fsum(turn.proposal_logprobs)
            for turn in turns
        ]
    elif selection == "uniform":
        log_weights = [0.0] * len(turns)
    else:
        raise ValueError(f"Unknown selection rule: {selection}")
    weights = normalized_weights(log_weights)
    selected = rng.choices(range(len(turns)), weights=weights, k=1)[0]
    return selected, weights, log_weights


def initialize_research(
    agent, max_total_tokens, sampling_budget_sec, research_budget=None, budget_scope="agent"
):
    if budget_scope not in {"agent", "environment"}:
        raise ValueError("budget_scope must be agent or environment")
    agent._research_budget_scope = budget_scope
    agent._research_budget = research_budget or ResearchBudget(
        max_total_tokens, sampling_budget_sec
    )
    agent._research_sample_serial = 0
    agent._research_responses = []


def research_event(agent, event, **values):
    with (agent.logs_dir / "research_events.jsonl").open("a") as stream:
        stream.write(json.dumps({"event": event, **values}) + "\n")


def finish_research(agent, context, stop_reason):
    budget = agent._research_budget
    selected = getattr(agent, "_research_selected", agent._research_responses)
    selected_base = [
        value for response in selected for value in response_scores(response)[0]
    ]
    details = dict(
        stop_reason=stop_reason, output_tokens=budget.output_tokens,
        input_tokens=budget.input_tokens, model_calls=budget.calls,
        model_seconds=budget.model_seconds,
        agent_seconds=time.monotonic() - agent._research_run_started,
        budget_elapsed_seconds=time.monotonic() - budget.started,
        environment_pre_agent_seconds=agent._research_run_started - budget.started,
        budget_scope=agent._research_budget_scope,
        unmeasured_generation_calls=budget.unmeasured_generation_calls,
        selected_base_score=math.fsum(selected_base),
        selected_scored_tokens=len(selected_base),
        selected_mean_base_score=(math.fsum(selected_base) / len(selected_base)
                                  if selected_base else None),
        hidden_verifier_used=False,
    )
    context.n_input_tokens = budget.input_tokens
    context.n_output_tokens = budget.output_tokens
    context.metadata = dict(context.metadata or {}, agent_power_research=details)
    research_event(agent, "finished", **details)


def response_scores(response):
    dual = (response.extra or {}).get("dual_logprobs", {})
    base = dual.get("base_logprobs", [])
    proposal = dual.get("proposal_logprobs", [])
    token_ids = response.completion_token_ids or []
    if not token_ids or len(base) != len(token_ids) or len(proposal) != len(token_ids):
        raise ValueError("Dual logprobs must cover every generated token, including stop tokens")
    if not all(math.isfinite(value) for value in base + proposal):
        raise ValueError("Nonfinite native or proposal logprob")
    return base, proposal


async def generate_research_turn(agent, chat, prompt, seed):
    budget = agent._research_budget
    budget.check()
    original_cap = chat._model.max_tokens
    requested_cap = min(original_cap, budget.output_limit - budget.output_tokens)
    chat._model.max_tokens = requested_cap
    started = time.monotonic()
    budget.calls += 1
    try:
        response = await chat.chat(prompt, seed=seed)
    except (Exception, asyncio.CancelledError) as error:
        budget.unmeasured_generation_calls += 1
        research_event(
            agent, "generation_error", seed=seed, error_type=type(error).__name__,
            message=str(error), seconds=time.monotonic() - started,
            partial_output_tokens_unknown=True,
        )
        raise
    finally:
        chat._model.max_tokens = original_cap
        budget.model_seconds += time.monotonic() - started
    elapsed = time.monotonic() - started
    usage = response.usage
    budget.output_tokens += usage.completion_tokens
    budget.input_tokens += usage.prompt_tokens
    agent._research_responses.append(response)
    base, proposal = response_scores(response)
    commands, complete, feedback, analysis, plan = IncrementalMCMCPowerSMC._parse(
        agent, response
    )
    agent._research_sample_serial += 1
    turn = RecordedActionTurn(
        commands=commands, complete=complete, feedback=feedback, analysis=analysis,
        plan=plan, response=response, base_logprobs=base, proposal_logprobs=proposal,
        sample_id=agent._research_sample_serial, input_prompt=prompt, seed=seed,
    )
    research_event(
        agent, "sample", sample_id=turn.sample_id, seed=seed, prompt=prompt,
        history=chat._messages[:-2], response=response.content,
        reasoning=response.reasoning_content, input_tokens=usage.prompt_tokens,
        output_tokens=usage.completion_tokens, seconds=elapsed,
        base_score=math.fsum(base), proposal_score=math.fsum(proposal),
        token_ids=response.completion_token_ids, base_logprobs=base,
        proposal_logprobs=proposal, configured_output_cap=original_cap,
        requested_output_cap=requested_cap,
        at_output_limit=usage.completion_tokens == requested_cap,
        context_budget=(response.extra or {}).get("context_budget"),
    )
    return turn


class AgentPowerResearch(Terminus2):
    """Finite-pool action SIR; K=1 is the same-policy ordinary Agent."""

    _init_llm = IncrementalMCMCPowerSMC._init_llm

    def __init__(
        self, *args, candidate_count=2, selection="sir", alpha=2.0,
        sampling_seed=7, max_total_tokens=12000, sampling_budget_sec=900,
        research_budget=None, budget_scope="agent", **kwargs,
    ):
        if candidate_count < 1 or selection not in {"sir", "uniform"}:
            raise ValueError("Require positive candidate_count and sir or uniform selection")
        if not math.isfinite(alpha) or alpha < 1:
            raise ValueError("Require finite alpha >= 1")
        kwargs["enable_summarize"] = False
        super().__init__(*args, **kwargs)
        self._candidate_count = candidate_count
        self._selection = selection
        self._alpha = alpha
        self._sampling_seed = sampling_seed
        self._research_turn_index = 0
        self._selection_rng = random.Random(sampling_seed)
        initialize_research(
            self, max_total_tokens, sampling_budget_sec, research_budget, budget_scope
        )
        self._research_selected = []
        self._research_stop_reason = "not_started"

    @staticmethod
    def name():
        return "agent-power-research"

    def version(self):
        return "2026.09.07.1"

    async def run(self, instruction, environment, context):
        self._research_run_started = time.monotonic()
        if self._research_budget_scope == "agent":
            self._research_budget.started = self._research_run_started
        try:
            await super().run(instruction, environment, context)
        finally:
            finish_research(self, context, self._research_stop_reason)

    async def _run_agent_loop(self, initial_prompt, chat, original_instruction=""):
        self._research_stop_reason = "exception"
        try:
            self._research_budget.check()
            async with asyncio.timeout(self._research_budget.remaining_seconds()):
                await super()._run_agent_loop(initial_prompt, chat, original_instruction)
            if self._research_stop_reason != "terminal":
                self._research_stop_reason = "max_turns_or_session_ended"
        except BudgetExhausted as error:
            self._research_stop_reason = str(error)
        except TimeoutError:
            self._research_stop_reason = "wall_budget"

    async def _execute_commands(self, commands, session):
        started = time.monotonic()
        try:
            return await super()._execute_commands(commands, session)
        finally:
            research_event(self, "tool_execution", command_count=len(commands),
                           seconds=time.monotonic() - started,
                           commands=[command.keystrokes for command in commands])

    async def _handle_llm_interaction(
        self, chat, prompt, original_instruction="", session=None
    ):
        turns = []
        for candidate in range(self._candidate_count):
            if turns:
                try:
                    self._research_budget.check()
                except BudgetExhausted:
                    break
            seed = self._sampling_seed + self._research_turn_index * 1009 + candidate
            turns.append(await generate_research_turn(self, _clone_chat(chat), prompt, seed))
        selected, weights, log_weights = select_action(
            turns, self._alpha, self._selection, self._selection_rng
        )
        turn = turns[selected]
        self._research_selected.append(turn.response)
        if turn.complete and self._pending_completion:
            self._research_stop_reason = "terminal"
        IncrementalMCMCPowerSMC._commit_planned_response(chat, prompt, turn.response)
        _charge_response_usage(chat, [candidate.response for candidate in turns])
        research_event(
            self, "selection", turn_index=self._research_turn_index,
            candidate_ids=[candidate.sample_id for candidate in turns],
            selected_sample_id=turn.sample_id, weights=weights,
            log_weights=log_weights, selection=self._selection,
            requested_candidates=self._candidate_count, actual_candidates=len(turns),
            ess=1.0 / math.fsum(weight * weight for weight in weights),
            hidden_verifier_used=False,
        )
        self._research_turn_index += 1
        return (
            turn.commands, turn.complete, turn.feedback, turn.analysis, turn.plan, turn.response
        )


class BudgetedArtifactMCMC(ArtifactMCMCPower):
    """Existing v14 kernel with the same request budget and added timings."""

    def __init__(
        self, *args, max_total_tokens=12000, sampling_budget_sec=900,
        budget_scope="agent", **kwargs,
    ):
        super().__init__(*args, sampling_budget_sec=sampling_budget_sec, **kwargs)
        initialize_research(
            self, max_total_tokens, sampling_budget_sec, budget_scope=budget_scope
        )

    async def run(self, instruction, environment, context):
        self._research_run_started = time.monotonic()
        if self._research_budget_scope == "agent":
            self._research_budget.started = self._research_run_started
        self._sampling_budget_sec = max(0.001, self._research_budget.remaining_seconds())
        try:
            await super().run(instruction, environment, context)
        finally:
            retained = getattr(self, "_retained", None)
            self._research_selected = [turn.response for turn in retained.turns] if retained else []
            finish_research(self, context, getattr(self, "_stop_reason", "exception"))

    async def _propose_next_turn(self, chat, prompt, seed):
        return await generate_research_turn(self, chat, prompt, seed)

    async def _execute_turn_commands(self, commands, session):
        started = time.monotonic()
        try:
            return await super()._execute_turn_commands(commands, session)
        finally:
            research_event(self, "tool_execution", command_count=len(commands),
                           seconds=time.monotonic() - started,
                           commands=[command.keystrokes for command in commands])

    async def _save_checkpoint(self, *args):
        started = time.monotonic()
        try:
            return await super()._save_checkpoint(*args)
        finally:
            research_event(self, "checkpoint_save_timing", seconds=time.monotonic() - started)

    async def _fork_checkpoint(self, *args):
        started = time.monotonic()
        try:
            return await super()._fork_checkpoint(*args)
        finally:
            research_event(self, "checkpoint_load_timing", seconds=time.monotonic() - started)


class ScriptedControlModel:
    """A fixed two-action fixture, not samples from the served language model."""

    def __init__(self, solution):
        self.solution = solution
        self.max_tokens = 80000
        self.calls = 0

    async def call(self, prompt, **kwargs):
        useful = self.calls % 2 == 1
        self.calls += 1
        command = self.solution if useful else ":"
        content = json.dumps(dict(
            analysis="Scripted positive control; not Qwen inference.",
            plan="Execute the supplied action.",
            commands=[dict(keystrokes=command + "\n", duration=1)],
            task_complete=True,
        ))
        return LLMResponse(
            content=content, model_name="scripted-fixed-pair-control",
            usage=UsageInfo(prompt_tokens=0, completion_tokens=1, cache_tokens=0, cost_usd=0),
            prompt_token_ids=[], completion_token_ids=[int(useful)],
            logprobs=[math.log(0.5)],
            extra={"synthetic_control": True, "dual_logprobs": {
                "base_logprobs": [-0.01 if useful else -100.0],
                "proposal_logprobs": [math.log(0.5)],
            }},
        )


class PositiveControlAgent(AgentPowerResearch):
    """Exercise selection, real terminal effects, publication and Harbor evaluation."""

    def __init__(self, *args, control_solution_path, **kwargs):
        super().__init__(*args, **kwargs)
        self._llm = ScriptedControlModel(Path(control_solution_path).read_text())
