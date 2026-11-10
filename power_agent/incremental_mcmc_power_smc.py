"""Incremental MCMC Power-SMC for Terminal-Bench 2.1.

Based on "Reasoning with sampling" approach:
- Stage k: Given fixed prefix (0 to (k-1)*B steps), propose next B steps
- Run MCMC over entire sequence (0 to k*B), allowing revision of earlier steps
- Fix the optimized sequence as prefix for next stage
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import random
import shlex
import time
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from harbor.agents.terminus_2.terminus_2 import Command, Terminus2
from harbor.agents.terminus_2.tmux_session import TmuxSession
from harbor.llms.base import LLMBackend, LLMResponse
from harbor.llms.chat import Chat
from harbor.models.agent.context import AgentContext
from harbor.models.metric import UsageInfo
from pnx.agentbay_env import AgentBayBranchSet, AgentBayEnvironment
from research.agents.public_prefix_branch_smc_20260830 import (
    AgentBayBranchEnvironmentView,
    _charge_response_usage,
    _clone_chat,
)
from research.sampling.power_sampling import (
    SGLangPowerSamplingLLM,
    _Usage,
    render_qwen_chat,
)


@dataclass
class ActionTurn:
    """One agent turn."""
    commands: list[Command]
    complete: bool
    feedback: str
    analysis: str
    plan: str
    response: LLMResponse
    base_logprobs: list[float]
    proposal_logprobs: list[float]
    observation: str = ""
    terminal: bool = False
    pending_completion_after: bool = False


@dataclass
class MCMCState:
    """State for MCMC optimization."""
    turns: list[ActionTurn]
    cumulative_base_score: float
    cumulative_proposal_score: float

    def log_weight(self, alpha: float) -> float:
        return alpha * self.cumulative_base_score - self.cumulative_proposal_score


class IncompleteGenerationError(RuntimeError):
    """Repeated model outputs ended before producing an action response."""


def stage_turn_index(turn_count: int, block_size: int) -> tuple[int, int]:
    """Return the zero-based stage and accumulated trajectory index for a turn."""
    if turn_count <= 0 or block_size <= 0:
        raise ValueError("turn_count and block_size must be positive")
    stage = (turn_count - 1) // block_size
    return stage, stage * block_size + (turn_count - 1) % block_size


class DualLogprobProposalLLM(SGLangPowerSamplingLLM):
    """One T=0.5 draw with aligned q_T and native p token logprobs."""

    @classmethod
    def _generation_content(cls, raw: str, stopped: bool) -> tuple[str, str | None, str]:
        content, reasoning = cls._split_reasoning(raw)
        if not stopped:
            return "", raw, "length"
        if "</think>" in raw:
            return content, reasoning, "complete"
        # Qwen can emit a direct JSON response followed by EOS without think tags.
        # Only test the whole response here; the existing action parser owns its schema.
        try:
            direct = json.loads(content)
        except json.JSONDecodeError:
            direct = None
        if isinstance(direct, dict):
            return content, None, "complete"
        return "", raw, "incomplete_reasoning"

    @staticmethod
    def _fit_prompt_ids(
        prompt_ids: list[int],
        *,
        context_limit: int,
        max_new_tokens: int,
        preserved_head_tokens: int = 8192,
    ) -> tuple[list[int], int]:
        """Fit a long chat into the server context while retaining task setup."""
        # SGLang rejects input + requested output >= its context limit.
        max_prompt_tokens = context_limit - max_new_tokens - 1
        if max_prompt_tokens <= 0:
            raise ValueError("context_limit must leave room for the prompt and boundary token")
        if len(prompt_ids) <= max_prompt_tokens:
            return prompt_ids, 0

        head_length = min(preserved_head_tokens, max_prompt_tokens // 2)
        tail_length = max_prompt_tokens - head_length
        fitted = prompt_ids[:head_length] + prompt_ids[-tail_length:]
        return fitted, len(prompt_ids) - len(fitted)

    async def call(
        self,
        prompt: str,
        message_history: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        logging_path: Path | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        del response_format
        messages = list(message_history or []) + [{"role": "user", "content": prompt}]
        prompt_ids = self.tokenizer.encode(
            render_qwen_chat(messages), add_special_tokens=False
        ).ids
        sampling_temperature = float(
            kwargs.get("sampling_temperature", self.proposal_temperature)
        )
        prompt_ids, truncated_prompt_tokens = self._fit_prompt_ids(
            prompt_ids,
            context_limit=self.max_input_tokens,
            max_new_tokens=self.max_tokens,
        )
        requested_seed = kwargs.get("seed")
        if requested_seed is not None:
            self._rng.seed(int(requested_seed))
        usage = _Usage()
        output_ids, proposal, base, stopped = await self._generate_suffix_at_temperature(
            prompt_ids, self.max_tokens, usage, sampling_temperature
        )
        if base is None:
            raise RuntimeError("native/base logprobs were not returned by SGLang")
        raw = self.tokenizer.decode(output_ids, skip_special_tokens=False)
        content, reasoning, generation_status = self._generation_content(raw, stopped)
        extra = {
            "finish_reason": "stop" if stopped else "length",
            "generation_status": generation_status,
            "dual_logprobs": {
                "proposal_temperature": sampling_temperature,
                "proposal_logprobs": proposal,
                "base_logprobs": base,
                "base_logprob_source": (
                    "temperature_1_rescore"
                    if usage.base_score_requests else "native_generated_token_query"
                ),
                "seed": requested_seed,
            },
            "context_budget": {
                "context_limit": self.max_input_tokens,
                "max_new_tokens": self.max_tokens,
                "truncated_prompt_tokens": truncated_prompt_tokens,
            },
        }
        if logging_path is not None:
            logging_path.write_text(json.dumps(extra, indent=2), encoding="utf-8")
        return LLMResponse(
            content=content,
            reasoning_content=reasoning,
            model_name=self.model_name,
            usage=UsageInfo(
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                cache_tokens=usage.cache_tokens,
                cost_usd=0.0,
            ),
            prompt_token_ids=prompt_ids,
            completion_token_ids=output_ids,
            logprobs=proposal,
            extra=extra,
        )

    async def continue_action_response(
        self,
        *,
        prompt: str,
        message_history: list[dict[str, Any]],
        prefix_token_ids: list[int],
        prefix_proposal_logprobs: list[float],
        prefix_base_logprobs: list[float],
        max_new_tokens: int,
        sampling_temperature: float,
        seed: int,
    ) -> LLMResponse:
        """Continue one assistant response without crossing an Agent boundary."""
        if not (len(prefix_token_ids) == len(prefix_proposal_logprobs)
                == len(prefix_base_logprobs)):
            raise ValueError('partial response tokens and scores must be aligned')
        if max_new_tokens <= 0:
            raise ValueError('max_new_tokens must be positive')
        if len(prefix_token_ids) + max_new_tokens > self.max_tokens:
            raise ValueError('partial response exceeds the per-turn token limit')

        messages = list(message_history) + [{"role": "user", "content": prompt}]
        prompt_ids = self.tokenizer.encode(
            render_qwen_chat(messages), add_special_tokens=False
        ).ids
        # Reserve the complete per-turn allowance before appending the partial
        # assistant response. This keeps prompt truncation stable across blocks.
        prompt_ids, truncated_prompt_tokens = self._fit_prompt_ids(
            prompt_ids,
            context_limit=self.max_input_tokens,
            max_new_tokens=self.max_tokens,
        )
        model_prefix = prompt_ids + list(prefix_token_ids)
        self._rng.seed(int(seed))
        usage = _Usage()
        generated, proposal, base, stopped = await self._generate_suffix_at_temperature(
            model_prefix, max_new_tokens, usage, float(sampling_temperature)
        )
        if base is None:
            raise RuntimeError('native/base logprobs were not returned by SGLang')

        output_ids = list(prefix_token_ids) + generated
        proposal_logprobs = list(prefix_proposal_logprobs) + proposal
        base_logprobs = list(prefix_base_logprobs) + base
        raw = self.tokenizer.decode(output_ids, skip_special_tokens=False)
        content, reasoning, generation_status = self._generation_content(raw, stopped)
        extra = {
            'finish_reason': 'stop' if stopped else 'length',
            'generation_status': generation_status,
            'dual_logprobs': {
                'proposal_temperature': float(sampling_temperature),
                'proposal_logprobs': proposal_logprobs,
                'base_logprobs': base_logprobs,
                'base_logprob_source': (
                    'temperature_1_rescore'
                    if usage.base_score_requests else 'native_generated_token_query'
                ),
                'seed': int(seed),
            },
            'context_budget': {
                'context_limit': self.max_input_tokens,
                'max_new_tokens': max_new_tokens,
                'truncated_prompt_tokens': truncated_prompt_tokens,
                'continuation_prefix_tokens': len(prefix_token_ids),
            },
        }
        return LLMResponse(
            content=content,
            reasoning_content=reasoning,
            model_name=self.model_name,
            usage=UsageInfo(
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                cache_tokens=usage.cache_tokens,
                cost_usd=0.0,
            ),
            prompt_token_ids=model_prefix,
            completion_token_ids=output_ids,
            logprobs=proposal_logprobs,
            extra=extra,
        )

    async def _generate_suffix_at_temperature(
        self,
        prefix_ids: list[int],
        max_new_tokens: int,
        usage: _Usage,
        temperature: float,
    ) -> tuple[list[int], list[float], list[float] | None, bool]:
        """Generate once while logging probabilities for the actual temperature."""
        payload = {
            "input_ids": prefix_ids,
            "sampling_params": {
                "max_new_tokens": max_new_tokens,
                "temperature": temperature,
                "top_p": 1.0,
                "top_k": -1,
                "stop_token_ids": self.stop_token_ids,
                "skip_special_tokens": False,
                "no_stop_trim": True,
                "sampling_seed": self._next_sampling_seed(),
            },
            "return_logprob": True,
            "return_text_in_logprobs": False,
            "logprob_start_len": max(len(prefix_ids) - 1, 0),
        }
        use_native_query = bool(
            self.sglang_dual_logprobs
            and getattr(self, "native_generated_token_query", True)
        )
        if use_native_query:
            payload["token_ids_logprob"] = [-1]
        started = time.monotonic()
        data = await self._post_generate(payload)
        meta = data.get("meta_info") or {}
        usage.add_meta(
            meta,
            request_kind="proposal_generation",
            elapsed_sec=time.monotonic() - started,
        )
        token_ids = [int(token_id) for token_id in data.get("output_ids") or []]
        rows = meta.get("output_token_logprobs") or []
        proposal_logprobs = [float(row[0]) for row in rows]
        if len(token_ids) != len(proposal_logprobs):
            raise RuntimeError("SGLang returned misaligned output IDs and logprobs")
        base_logprobs = None
        if self.sglang_dual_logprobs:
            base_rows = meta.get("output_token_ids_logprobs") or []
            aligned = use_native_query and len(base_rows) == len(token_ids)
            native = []
            if aligned:
                for token_id, row in zip(token_ids, base_rows, strict=True):
                    if (not isinstance(row, list) or len(row) != 1
                            or not isinstance(row[0], (list, tuple))
                            or len(row[0]) < 2 or int(row[0][1]) != token_id):
                        aligned = False
                        break
                    native.append(float(row[0][0]))
            if aligned:
                base_logprobs = native
            else:
                # Older stock SGLang versions cannot safely batch requests that
                # carry token_ids_logprob with ordinary prefill requests: the
                # mixed batch can put None into the token-id tensor and crash
                # the scheduler. The capability flag disables token-id queries
                # for every request on those servers, so this path always
                # echo-scores the sampled suffix at T=1 instead.
                score_started = time.monotonic()
                scored = await self._post_generate({
                    "input_ids": prefix_ids + token_ids,
                    "sampling_params": {
                        "max_new_tokens": 0,
                        "temperature": 1.0,
                    },
                    "return_logprob": True,
                    "return_text_in_logprobs": False,
                    "logprob_start_len": max(len(prefix_ids) - 1, 0),
                })
                score_meta = scored.get("meta_info") or {}
                usage.add_meta(
                    score_meta,
                    request_kind="base_score",
                    elapsed_sec=time.monotonic() - score_started,
                )
                rows = score_meta.get("input_token_logprobs") or []
                rows = rows[1:]
                if (len(rows) != len(token_ids)
                        or [int(row[1]) for row in rows] != token_ids):
                    raise RuntimeError(
                        "SGLang base rescore did not align with generated tokens"
                    )
                base_logprobs = [float(row[0]) for row in rows]
        finish = meta.get("finish_reason") or {}
        stopped = finish.get("type") == "stop" or any(
            token_id in self.stop_token_ids for token_id in token_ids
        )
        return token_ids, proposal_logprobs, base_logprobs, stopped


class IncrementalMCMCPowerSMC(Terminus2):
    """Incremental MCMC Power-SMC agent following 'Reasoning with sampling'."""

    def __init__(
        self,
        *args: Any,
        block_size: int = 4,
        mcmc_steps: int = 10,
        fixed_alpha: float = 2.0,
        proposal_temperature: float = 0.5,
        incumbent_temperature: float | None = None,
        sampling_seed: int = 20260903,
        score_mode: str = "strict_full_score",
        max_turns: int | None = 20,
        branch_idle_wait_timeout_sec: float = 14400.0,
        **kwargs: Any,
    ) -> None:
        self._block_size = int(block_size)
        self._mcmc_steps = int(mcmc_steps)
        if self._block_size <= 0 or self._mcmc_steps <= 0:
            raise ValueError("block_size and mcmc_steps must be positive")
        self._fixed_alpha = float(fixed_alpha)
        self._proposal_temperature = float(proposal_temperature)
        configured_temperature = kwargs.get("temperature")
        self._incumbent_temperature = float(
            (1.0 if configured_temperature is None else configured_temperature)
            if incumbent_temperature is None else incumbent_temperature
        )
        self._sampling_seed = int(sampling_seed)
        self._score_mode = score_mode
        self._branch_idle_wait_timeout_sec = float(branch_idle_wait_timeout_sec)
        if self._branch_idle_wait_timeout_sec <= 0.0:
            raise ValueError("branch_idle_wait_timeout_sec must be positive")
        self._rng = random.Random(sampling_seed)
        self._environment: AgentBayEnvironment | None = None
        self._stage = 0
        self._turn_count = 0
        self._diagnostics: list[dict[str, Any]] = []
        self._accumulated_state: MCMCState | None = None
        self._stage_start_index = 0
        self._next_state_index = 0
        self._expected_prompt: str | None = None
        self._prompt_mismatches = 0
        self._prompt_mismatch_details: list[dict[str, Any]] = []
        self._branch_replay_mismatch_details: list[dict[str, Any]] = []
        self._speculative_environment_calls = 0
        if max_turns is None:
            max_turns = self._block_size * self._mcmc_steps
        llm_options = dict(kwargs.get("llm_kwargs") or {})
        llm_options["proposal_temperature"] = self._proposal_temperature
        kwargs["llm_kwargs"] = llm_options
        super().__init__(*args, max_turns=max_turns, **kwargs)

    @staticmethod
    def name() -> str:
        return "incremental-mcmc-power-smc"

    def version(self) -> str:
        return "2026.09.05.3"

    @staticmethod
    def _noninteractive_shell_command() -> str:
        # tmux 3.1 (used by some TB2.1 images) has no `new-session -e`.
        return (
            "export PAGER=cat GIT_PAGER=cat SYSTEMD_PAGER=cat "
            "MANPAGER=cat LESS=-FRX"
        )

    async def _initialize_shell_environment(self, session: TmuxSession) -> None:
        await session.send_keys(
            [self._noninteractive_shell_command(), "Enter"],
            min_timeout_sec=0.2,
        )
        await session.get_incremental_output()

    @staticmethod
    def _prompts_equivalent(expected: str, actual: str) -> bool:
        """Ignore only tmux's variable number of empty trailing pane rows."""
        return expected.rstrip("\n") == actual.rstrip("\n")

    @staticmethod
    def _prompt_diff(expected: str, actual: str) -> dict[str, Any]:
        """Describe the first semantic prompt difference without storing full prompts."""
        expected = expected.rstrip("\n")
        actual = actual.rstrip("\n")
        prefix = 0
        shared_limit = min(len(expected), len(actual))
        while prefix < shared_limit and expected[prefix] == actual[prefix]:
            prefix += 1

        suffix = 0
        suffix_limit = shared_limit - prefix
        while (
            suffix < suffix_limit
            and expected[len(expected) - suffix - 1]
            == actual[len(actual) - suffix - 1]
        ):
            suffix += 1

        context_start = max(0, prefix - 300)
        expected_end = min(len(expected), prefix + 700)
        actual_end = min(len(actual), prefix + 700)
        return {
            "expected_length": len(expected),
            "actual_length": len(actual),
            "common_prefix_length": prefix,
            "common_suffix_length": suffix,
            "expected_sha256": hashlib.sha256(expected.encode()).hexdigest(),
            "actual_sha256": hashlib.sha256(actual.encode()).hexdigest(),
            "expected_context": expected[context_start:expected_end],
            "actual_context": actual[context_start:actual_end],
        }

    @classmethod
    def _init_llm(
        cls,
        llm_backend: LLMBackend | str,
        model_name: str,
        temperature: float | None,
        collect_rollout_details: bool,
        llm_kwargs: dict[str, Any] | None,
        api_base: str | None = None,
        **kwargs: Any,
    ) -> DualLogprobProposalLLM:
        del llm_backend, kwargs
        options = dict(llm_kwargs or {})
        tokenizer_path = options.pop("tokenizer_path")
        max_tokens = int(options.pop("max_tokens", 8192))
        native_generated_token_query = bool(
            options.pop("native_generated_token_query", True)
        )
        proposal_temperature = float(
            options.pop("proposal_temperature", temperature or 0.5)
        )
        llm_class = getattr(cls, 'LLM_CLASS', DualLogprobProposalLLM)
        llm = llm_class(
            model_name=model_name,
            api_base=api_base or "",
            tokenizer_path=tokenizer_path,
            alpha=1.01,
            proposal_temperature=proposal_temperature,
            mcmc_steps=0,
            block_count=1,
            max_tokens=max_tokens,
            collect_rollout_details=collect_rollout_details,
            sglang_dual_logprobs=True,
            **options,
        )
        llm.native_generated_token_query = native_generated_token_query

        return llm

    async def setup(self, environment: Any) -> None:
        if not isinstance(environment, AgentBayEnvironment):
            raise TypeError("Incremental MCMC Power-SMC requires AgentBayEnvironment")
        if self._record_terminal_session:
            raise ValueError("record_terminal_session must be false for branch snapshots")
        self._environment = environment
        self._environment._branch_idle_wait_timeout_sec = max(
            self._environment._branch_idle_wait_timeout_sec,
            self._branch_idle_wait_timeout_sec,
        )
        await super().setup(environment)
        await self._initialize_shell_environment(self._session)

    def _seed(self, stage: int, iteration: int) -> int:
        value = f"{self._sampling_seed}\0{stage}\0{iteration}"
        return int.from_bytes(hashlib.sha256(value.encode()).digest()[:8], "big") % (2**31 - 1)

    def _parse(self, response: LLMResponse) -> tuple[list[Command], bool, str, str, str]:
        parsed = self._parser.parse_response(response.content)
        feedback = ""
        if parsed.error:
            feedback = f"ERROR: {parsed.error}"
            if parsed.warning:
                feedback += f"\nWARNINGS: {parsed.warning}"
        elif parsed.warning:
            feedback = f"WARNINGS: {parsed.warning}"
        commands = [Command(item.keystrokes, min(item.duration, 60)) for item in parsed.commands]
        return commands, parsed.is_task_complete, feedback, parsed.analysis, parsed.plan

    def _turn_scores(self, response: LLMResponse) -> tuple[float, float, list[float], list[float]]:
        """Extract base and proposal logprobs from response."""
        dual = (response.extra or {}).get("dual_logprobs") or {}
        base = [float(value) for value in dual.get("base_logprobs") or []]
        proposal = [float(value) for value in dual.get("proposal_logprobs") or []]
        if not base or len(base) != len(proposal):
            # Write debug info - use absolute path that works in container
            debug_file = Path("/app/incremental_mcmc_debug.json")
            debug_data = {
                "error": "dual token logprobs are missing or misaligned",
                "response_extra_keys": list((response.extra or {}).keys()),
                "dual_logprobs_keys": list(dual.keys()),
                "base_length": len(base),
                "proposal_length": len(proposal),
                "response_extra": response.extra,
                "llm_type": type(self._llm).__name__ if hasattr(self, '_llm') else "no _llm attribute",
            }
            with open(debug_file, "w") as f:
                json.dump(debug_data, f, indent=2)
            raise RuntimeError(f"dual token logprobs are missing or misaligned (debug written to {debug_file})")
        if self._score_mode == "strict_full_score":
            return math.fsum(base), math.fsum(proposal), base, proposal
        return math.fsum(base) / len(base), math.fsum(proposal) / len(proposal), base, proposal

    async def _make_branch_session(
        self, branch_set: AgentBayBranchSet, index: int, cwd: str
    ) -> TmuxSession:
        assert self._environment is not None
        view = AgentBayBranchEnvironmentView(self._environment, branch_set, index)
        await view.exec("rm -rf /tmp/tmux-*", user="root", timeout_sec=30)
        branch_session = TmuxSession(
            session_name=self.name(),
            environment=view,
            logging_path=PurePosixPath(f"/logs/agent/mcmc-power-smc-{index}.pane"),
            local_asciinema_recording_path=None,
            remote_asciinema_recording_path=None,
            pane_width=self._tmux_pane_width,
            pane_height=self._tmux_pane_height,
            extra_env=self._extra_env,
            user=self._environment.default_user,
        )
        await branch_session.start()
        await self._initialize_shell_environment(branch_session)
        await branch_session.send_keys([f"cd -- {shlex.quote(cwd)}", "Enter"], min_timeout_sec=0.5)
        await branch_session.get_incremental_output()
        await self._environment.require_branch_shell_state_equivalent(
            branch_set,
            index,
            self.name(),
        )
        # The equivalence probe writes into the pane; keep it out of the next
        # model observation.
        await branch_session.get_incremental_output()
        return branch_session

    async def _propose_next_turn(
        self,
        chat: Chat,
        prompt: str,
        seed: int,
        sampling_temperature: float | None = None,
    ) -> ActionTurn:
        """Sample one turn from chat."""
        response = await chat.chat(
            prompt,
            seed=seed,
            sampling_temperature=(
                getattr(
                    self,
                    '_active_sampling_temperature',
                    getattr(self, '_proposal_temperature', 0.5),
                ) if sampling_temperature is None else sampling_temperature
            ),
        )
        generation_status = (response.extra or {}).get("generation_status", "complete")
        if generation_status != "complete":
            commands, complete, analysis, plan = [], False, "", ""
            feedback = (
                f"ERROR: Previous generation ended before a complete action response "
                f"({generation_status}). No commands were executed. "
                "Finish reasoning concisely and return the required action JSON."
            )
        else:
            commands, complete, feedback, analysis, plan = self._parse(response)
        base_score, prop_score, base_logs, prop_logs = self._turn_scores(response)
        return ActionTurn(
            commands=commands,
            complete=complete,
            feedback=feedback,
            analysis=analysis,
            plan=plan,
            response=response,
            base_logprobs=base_logs,
            proposal_logprobs=prop_logs
        )

    def _transition_after_turn(
        self,
        turn: ActionTurn,
        terminal_output: str,
        pending_completion: bool,
    ) -> tuple[str, bool, bool]:
        """Mirror Terminus2's prompt and two-step completion transition."""
        if turn.feedback and "ERROR:" in turn.feedback:
            prompt = (
                f"Previous response had parsing errors:\n{turn.feedback}\n\n"
                f"Please fix these issues and provide a proper "
                f"{self._get_error_response_type()}."
            )
            return prompt, pending_completion, False

        if turn.complete:
            if pending_completion:
                return terminal_output, True, True
            return self._get_completion_confirmation_message(terminal_output), True, False

        if turn.feedback and "WARNINGS:" in turn.feedback:
            prompt = (
                f"Previous response had warnings:\n{turn.feedback}\n\n"
                f"{self._limit_output_length(terminal_output)}"
            )
        else:
            prompt = self._limit_output_length(terminal_output)
        return prompt, False, False

    async def _advance_turn_in_branch(
        self,
        turn: ActionTurn,
        session: TmuxSession,
        pending_completion: bool,
        *,
        record_transition: bool = True,
    ) -> tuple[str, bool, bool]:
        if turn.feedback and "ERROR:" in turn.feedback:
            terminal_output = ""
        else:
            _, terminal_output = await super()._execute_commands(turn.commands, session)
            self._speculative_environment_calls += len(turn.commands)
        observation, pending_after, terminal = self._transition_after_turn(
            turn, terminal_output, pending_completion
        )
        if record_transition:
            turn.observation = observation
            turn.pending_completion_after = pending_after
            turn.terminal = terminal
        return observation, pending_after, terminal

    async def _sample_branch_suffix(
        self,
        chat: Chat,
        prompt: str,
        seed: int,
        count: int,
        session: TmuxSession,
        pending_completion: bool,
        sampled_responses: list[LLMResponse],
    ) -> list[ActionTurn]:
        turns: list[ActionTurn] = []
        next_prompt = prompt
        pending = pending_completion
        for index in range(count):
            turn = await self._propose_next_turn(chat, next_prompt, seed + index)
            sampled_responses.append(turn.response)
            turns.append(turn)
            next_prompt, pending, terminal = await self._advance_turn_in_branch(
                turn, session, pending
            )
            if terminal:
                break
        return turns

    async def _replay_prefix_in_branch(
        self,
        turns: list[ActionTurn],
        chat: Chat,
        prompt: str,
        session: TmuxSession,
        pending_completion: bool,
    ) -> tuple[str, bool, bool, int]:
        next_prompt = prompt
        pending = pending_completion
        mismatches = 0
        for turn in turns:
            expected_observation = turn.observation
            self._commit_planned_response(chat, next_prompt, turn.response)
            next_prompt, pending, terminal = await self._advance_turn_in_branch(
                turn,
                session,
                pending,
                record_transition=False,
            )
            if not self._prompts_equivalent(expected_observation, next_prompt):
                mismatches += 1
                detail = self._prompt_diff(expected_observation, next_prompt)
                detail.update(
                    {
                        "stage": self._stage,
                        "replayed_turn_index": len(
                            self._branch_replay_mismatch_details
                        ),
                    }
                )
                self._branch_replay_mismatch_details.append(detail)
            if terminal:
                return next_prompt, pending, True, mismatches
        return next_prompt, pending, False, mismatches

    def _compute_state_score(self, turns: list[ActionTurn]) -> tuple[float, float]:
        """Compute cumulative base and proposal scores."""
        all_base = []
        all_prop = []
        for turn in turns:
            all_base.extend(turn.base_logprobs)
            all_prop.extend(turn.proposal_logprobs)

        if self._score_mode == "strict_full_score":
            return math.fsum(all_base), math.fsum(all_prop)
        if not all_base or not all_prop:
            return 0.0, 0.0
        return math.fsum(all_base) / len(all_base), math.fsum(all_prop) / len(all_prop)

    async def _mcmc_iteration(
        self,
        current_state: MCMCState,
        stage_chat: Chat,
        prompt: str,
        seed: int,
        fixed_prefix_len: int,
        sampled_responses: list[LLMResponse],
        session: TmuxSession,
        pending_completion: bool,
        stage_max_turns: int,
    ) -> tuple[MCMCState, bool, int]:
        """Refine only the new block; already executed turns are a fixed prefix."""
        total_turns = len(current_state.turns)
        if total_turns <= fixed_prefix_len:
            return current_state, False, 0

        cut_point = self._rng.randint(fixed_prefix_len, total_turns - 1)

        prefix_turns = current_state.turns[:cut_point]
        proposal_chat = _clone_chat(stage_chat)
        block_prefix = current_state.turns[fixed_prefix_len:cut_point]
        (
            suffix_prompt,
            suffix_pending,
            prefix_terminal,
            replay_mismatches,
        ) = await self._replay_prefix_in_branch(
            block_prefix,
            proposal_chat,
            prompt,
            session,
            pending_completion,
        )
        if prefix_terminal or replay_mismatches:
            return current_state, False, replay_mismatches

        # Always regenerate up to the fixed stage boundary. A terminal suffix
        # may be shorter, but a later transition must still be able to propose
        # a longer state for the MH kernel to have reverse support.
        num_remaining = stage_max_turns - cut_point
        new_turns = await self._sample_branch_suffix(
            proposal_chat,
            suffix_prompt,
            seed,
            num_remaining,
            session,
            suffix_pending,
            sampled_responses,
        )

        # task_complete is the turn-level analogue of EOS. A proposal ending in
        # it is a shorter sequence; turns after it are not part of that state.
        proposed_turns = prefix_turns + new_turns
        proposed_base, proposed_prop = self._compute_state_score(proposed_turns)

        proposed_state = MCMCState(
            turns=proposed_turns,
            cumulative_base_score=proposed_base,
            cumulative_proposal_score=proposed_prop
        )

        log_target_ratio = self._fixed_alpha * (proposed_base - current_state.cumulative_base_score)
        log_proposal_ratio = current_state.cumulative_proposal_score - proposed_prop
        current_cut_count = total_turns - fixed_prefix_len
        proposed_cut_count = len(proposed_turns) - fixed_prefix_len
        if proposed_cut_count <= 0:
            return current_state, False, replay_mismatches
        log_cutpoint_ratio = math.log(current_cut_count) - math.log(proposed_cut_count)
        log_acceptance = log_target_ratio + log_proposal_ratio + log_cutpoint_ratio
        acceptance = 1.0 if log_acceptance >= 0.0 else math.exp(log_acceptance)

        if self._rng.random() <= acceptance:
            return proposed_state, True, replay_mismatches
        return current_state, False, replay_mismatches

    async def _optimize_stage(
        self,
        chat: Chat,
        prompt: str,
        canonical_session: TmuxSession,
    ) -> tuple[MCMCState, list[LLMResponse], int, int]:
        assert self._environment is not None
        branch_count = max(2, self._mcmc_steps + 1)
        branch_set = await self._environment.create_branch_set(
            branch_count, idle_tmux_session=self.name()
        )
        cwd = branch_set.canonical_shell_state.cwd if branch_set.canonical_shell_state else "/"
        sampled_responses: list[LLMResponse] = []
        replay_mismatches = 0
        try:
            initial_session = await self._make_branch_session(branch_set, 0, cwd)
            stage_chat = _clone_chat(chat)
            initial_chat = _clone_chat(stage_chat)
            new_turns = await self._sample_branch_suffix(
                initial_chat,
                prompt,
                self._seed(self._stage, 0),
                self._block_size,
                initial_session,
                self._pending_completion,
                sampled_responses,
            )
            previous_turns = (
                list(self._accumulated_state.turns) if self._accumulated_state else []
            )
            self._stage_start_index = len(previous_turns)
            stage_max_turns = self._stage_start_index + self._block_size
            extended_turns = previous_turns + new_turns
            base_score, prop_score = self._compute_state_score(extended_turns)
            current_state = MCMCState(
                turns=extended_turns,
                cumulative_base_score=base_score,
                cumulative_proposal_score=prop_score,
            )

            accepts = 0
            for iteration in range(self._mcmc_steps):
                proposal_session = await self._make_branch_session(
                    branch_set, iteration + 1, cwd
                )
                current_state, accepted, mismatches = await self._mcmc_iteration(
                    current_state,
                    stage_chat,
                    prompt,
                    self._seed(self._stage, iteration + 1),
                    self._stage_start_index,
                    sampled_responses,
                    proposal_session,
                    self._pending_completion,
                    stage_max_turns,
                )
                replay_mismatches += mismatches
                if accepted:
                    accepts += 1
            return current_state, sampled_responses, accepts, replay_mismatches
        finally:
            if self._environment._active_branch_set == branch_set:
                await asyncio.shield(self._environment.discard_branch_set(branch_set))
            # Capturing the canonical shell state writes a private probe into
            # the incumbent pane. Advance the real session cursor before the
            # selected command runs so this probe cannot contaminate its
            # observation and invalidate the rest of the selected block.
            await asyncio.shield(canonical_session.get_incremental_output())

    @staticmethod
    def _commit_planned_response(chat: Chat, prompt: str, response: LLMResponse) -> None:
        """Commit one selected response while preserving the real observation history."""
        assistant = {"role": "assistant", "content": response.content}
        if chat._interleaved_thinking and response.reasoning_content:
            assistant["reasoning_content"] = response.reasoning_content
        chat._messages.extend([{"role": "user", "content": prompt}, assistant])
        chat._accumulate_rollout_details(response)
        chat._last_response_id = None

    async def _handle_llm_interaction(
        self,
        chat: Chat,
        prompt: str,
        original_instruction: str = "",
        session: TmuxSession | None = None,
    ) -> tuple[list[Command], bool, str, str, str, LLMResponse]:
        """Override to implement incremental MCMC."""
        del original_instruction

        if session is None or self._environment is None:
            return await super()._handle_llm_interaction(chat, prompt, session=session)

        self._turn_count += 1

        expected_prompt = self._expected_prompt
        prompt_matches_plan = expected_prompt is None or self._prompts_equivalent(
            expected_prompt, prompt
        )
        self._expected_prompt = None
        if not prompt_matches_plan and self._accumulated_state is not None:
            self._prompt_mismatches += 1
            assert expected_prompt is not None
            mismatch = self._prompt_diff(expected_prompt, prompt)
            mismatch["turn_count"] = self._turn_count
            self._prompt_mismatch_details.append(mismatch)
            print(
                "Canonical prompt mismatch at turn "
                f"{self._turn_count}: expected={mismatch['expected_sha256'][:12]} "
                f"actual={mismatch['actual_sha256'][:12]}"
            )
            committed_turns = self._accumulated_state.turns[: self._next_state_index]
            base_score, prop_score = self._compute_state_score(committed_turns)
            self._accumulated_state = MCMCState(
                turns=committed_turns,
                cumulative_base_score=base_score,
                cumulative_proposal_score=prop_score,
            )

        # Extend only after every turn in the retained state has been committed.
        # State lengths are variable because task_complete acts like EOS.
        if (
            self._accumulated_state is None
            or self._next_state_index >= len(self._accumulated_state.turns)
        ):
            # Start new stage
            self._stage += 1
            print(f"\n{'='*80}")
            print(f"Stage {self._stage}: Starting MCMC optimization (block_size={self._block_size}, mcmc_steps={self._mcmc_steps})")
            print(f"{'='*80}")

            current_state, sampled_responses, accepts, replay_mismatches = (
                await self._optimize_stage(chat, prompt, session)
            )

            print(f"Stage {self._stage} completed: {accepts}/{self._mcmc_steps} accepts")
            print(f"Final base score: {current_state.cumulative_base_score:.2f}")

            self._accumulated_state = current_state
            selected_response_ids = {
                id(turn.response)
                for turn in current_state.turns[self._stage_start_index :]
            }
            _charge_response_usage(
                chat,
                [
                    response
                    for response in sampled_responses
                    if id(response) not in selected_response_ids
                ],
            )

            # Save diagnostics
            self._diagnostics.append({
                "stage": self._stage,
                "turn_count": self._turn_count,
                "total_turns": len(current_state.turns),
                "stage_start_index": self._stage_start_index,
                "stage_length": len(current_state.turns) - self._stage_start_index,
                "terminal": bool(current_state.turns[-1].terminal),
                "branch_replay_mismatches": replay_mismatches,
                "branch_replay_mismatch_details": list(
                    self._branch_replay_mismatch_details
                ),
                "canonical_prompt_mismatches": self._prompt_mismatches,
                "canonical_prompt_mismatch_details": list(
                    self._prompt_mismatch_details
                ),
                "speculative_environment_calls": self._speculative_environment_calls,
                "base_score": current_state.cumulative_base_score,
                "proposal_score": current_state.cumulative_proposal_score,
                "log_weight": current_state.log_weight(self._fixed_alpha),
                "accepts": accepts,
                "acceptance_rate": accepts / self._mcmc_steps
            })

        turn = self._accumulated_state.turns[self._next_state_index]
        self._next_state_index += 1
        self._expected_prompt = turn.observation
        self._commit_planned_response(chat, prompt, turn.response)
        return (turn.commands, turn.complete, turn.feedback, turn.analysis, turn.plan, turn.response)

    async def run(self, instruction: str, environment: Any, context: AgentContext) -> None:
        self._stage = 0
        self._turn_count = 0
        self._diagnostics = []
        self._accumulated_state = None
        self._stage_start_index = 0
        self._next_state_index = 0
        self._expected_prompt = None
        self._prompt_mismatches = 0
        self._prompt_mismatch_details = []
        self._branch_replay_mismatch_details = []
        self._speculative_environment_calls = 0
        try:
            await super().run(instruction, environment, context)
        finally:
            # Save diagnostics
            if self._diagnostics:
                diag_path = self.logs_dir / "incremental_mcmc_diagnostics.jsonl"
                with open(diag_path, "w") as f:
                    for entry in self._diagnostics:
                        f.write(json.dumps(entry) + "\n")

            context.metadata = dict(context.metadata or {})
            context.metadata["incremental_mcmc_power_smc"] = {
                "block_size": self._block_size,
                "mcmc_steps": self._mcmc_steps,
                "fixed_alpha": self._fixed_alpha,
                "branch_idle_wait_timeout_sec": self._branch_idle_wait_timeout_sec,
                "stages": self._stage,
                "turns": self._turn_count,
                "canonical_prompt_mismatches": self._prompt_mismatches,
                "canonical_prompt_mismatch_details": list(
                    self._prompt_mismatch_details
                ),
                "branch_replay_mismatch_details": list(
                    self._branch_replay_mismatch_details
                ),
                "speculative_environment_calls": self._speculative_environment_calls,
            }
