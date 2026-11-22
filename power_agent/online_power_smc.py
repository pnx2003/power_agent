"""Receding-horizon Agent Power-SMC for Terminal-Bench 2.1."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import math
import random
import re
import shlex
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from harbor.agents.terminus_2.terminus_2 import Command, Terminus2
from harbor.agents.terminus_2.tmux_session import TmuxSession
from harbor.llms.base import LLMBackend, LLMResponse
from harbor.llms.chat import Chat
from harbor.models.agent.context import AgentContext
from harbor.models.metric import UsageInfo
from pnx.agentbay_env import AgentBayBranchSet, AgentBayEnvironment
from pnx.canonical_shell_state import (
    CanonicalShellState,
    CanonicalShellStateError,
    CanonicalShellStateMismatchError,
)
from research.agents.public_prefix_branch_smc_20260830 import (
    AgentBayBranchEnvironmentView,
    _adopt_selected_chat,
    _clone_chat,
)
from research.sampling.power_sampling import (
    SGLangPowerSamplingLLM,
    _Usage,
    render_qwen_chat,
)

MODES = {"iid_rollout", "fixed_power_smc", "adaptive_power_smc"}
SCORE_MODES = {"turn_normalized", "strict_full_score"}
WEIGHT_MODES = {"whole_power", "phase_power", "phase_feedback"}

_EVIDENCE_FAILURE = re.compile(
    r"\b(?:traceback|exception|error|failed|failure|not found|no such file|"
    r"permission denied|timed out|timeout|cannot|could not|fatal)\b",
    re.IGNORECASE,
)
_EVIDENCE_SUCCESS = re.compile(
    r"\b(?:passed|success(?:fully)?|created|updated|wrote|written|valid|verified|"
    r"completed|saved|installed)\b",
    re.IGNORECASE,
)


def normalize_log_weights(log_weights: Sequence[float]) -> list[float]:
    if not log_weights:
        raise ValueError("at least one log weight is required")
    maximum = max(log_weights)
    shifted = [math.exp(value - maximum) for value in log_weights]
    total = math.fsum(shifted)
    return [value / total for value in shifted]


def effective_sample_size(weights: Sequence[float]) -> float:
    return 1.0 / math.fsum(weight * weight for weight in weights)


def choose_adaptive_alpha(
    cumulative_base: Sequence[float],
    cumulative_proposal: Sequence[float],
    candidates: Sequence[float],
    target_ratio: float,
) -> tuple[float, list[float], float, dict[str, float]]:
    if len(cumulative_base) != len(cumulative_proposal) or not cumulative_base:
        raise ValueError("base/proposal scores must be non-empty and aligned")
    n = len(cumulative_base)
    rows: list[tuple[float, float, list[float]]] = []
    for alpha in sorted(candidates):
        weights = normalize_log_weights(
            [
                alpha * base - proposal
                for base, proposal in zip(cumulative_base, cumulative_proposal, strict=True)
            ]
        )
        ratio = effective_sample_size(weights) / n
        rows.append((abs(ratio - target_ratio), alpha, weights))
    _, selected, weights = min(rows, key=lambda row: (row[0], row[1]))
    ratio = effective_sample_size(weights) / n
    return (
        selected,
        weights,
        ratio,
        {
            str(alpha): effective_sample_size(candidate_weights) / n
            for _, alpha, candidate_weights in rows
        },
    )


def systematic_resample(weights: Sequence[float], rng: random.Random) -> list[int]:
    n = len(weights)
    start = rng.random() / n
    positions = [start + index / n for index in range(n)]
    result: list[int] = []
    cumulative = weights[0]
    source = 0
    for position in positions:
        while position > cumulative and source + 1 < n:
            source += 1
            cumulative += weights[source]
        result.append(source)
    return result


class DualLogprobProposalLLM(SGLangPowerSamplingLLM):
    """Proposal sampler with native or stock-SGLang base scoring.

    The historical class name is retained because response metadata contains
    aligned ``base_logprobs`` and ``proposal_logprobs``. On stock SGLang the
    base values come from a separate temperature-1 prefill request.
    """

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
        requested_seed = kwargs.get("seed")
        if requested_seed is not None:
            self._rng.seed(int(requested_seed))
        usage = _Usage()
        output_ids, proposal, base, _ = await self._generate_suffix(
            prompt_ids, self.max_tokens, usage
        )
        if base is None:
            # Stock SGLang does not implement the sampled-token query. Score
            # the exact sampled suffix under the T=1 base policy instead.
            base, _ = await self._score_under_base(prompt_ids, output_ids, usage)
        raw = self.tokenizer.decode(output_ids, skip_special_tokens=False)
        content, reasoning = self._split_reasoning(raw)
        # Keep the boundary in token space.  Re-encoding the two decoded
        # strings is not reliable around Qwen's special tokens, so phase
        # weighted objectives use the original sampled IDs and delimiter IDs.
        close_ids = self.tokenizer.encode("</think>", add_special_tokens=False).ids
        reasoning_token_count = len(output_ids)
        if close_ids:
            for index in range(max(0, len(output_ids) - len(close_ids) + 1)):
                if output_ids[index : index + len(close_ids)] == close_ids:
                    reasoning_token_count = index + len(close_ids)
                    break
        extra = {
            "dual_logprobs": {
                "proposal_temperature": self.proposal_temperature,
                "proposal_logprobs": proposal,
                "base_logprobs": base,
                "base_logprob_source": (
                    "temperature_1_rescore"
                    if usage.base_score_requests
                    else "native_generated_token_query"
                ),
                "reasoning_token_count": reasoning_token_count,
                "action_token_count": len(output_ids) - reasoning_token_count,
                "seed": requested_seed,
            }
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


@dataclass
class Particle:
    particle_id: str
    branch_index: int
    env: Any
    session: TmuxSession
    history: Chat
    root_action: tuple[list[Command], bool, str, str, str, LLMResponse] | None = None
    root_chat: Chat | None = None
    actions: list[list[Command]] = field(default_factory=list)
    observations: list[str] = field(default_factory=list)
    cumulative_log_weight: float = 0.0
    cumulative_base_score: float = 0.0
    cumulative_proposal_score: float = 0.0
    cumulative_reasoning_base_score: float = 0.0
    cumulative_action_base_score: float = 0.0
    cumulative_reasoning_proposal_score: float = 0.0
    cumulative_action_proposal_score: float = 0.0
    cumulative_evidence_score: float = 0.0
    evidence_potential: float = 0.0
    base_logprobs: list[list[float]] = field(default_factory=list)
    proposal_logprobs: list[list[float]] = field(default_factory=list)
    ancestor_id: str | None = None
    selected_alpha_history: list[float] = field(default_factory=list)
    prompt: str = ""
    pending_completion: bool = False
    terminal: bool = False


class OnlinePowerSMCTerminus(Terminus2):
    """N-particle, H-turn receding-horizon Power-SMC agent."""

    def __init__(
        self,
        *args: Any,
        mode: str,
        particle_count: int = 8,
        lookahead_horizon: int = 4,
        fixed_alpha: float = 1.01,
        adaptive_alpha_candidates: Sequence[float] = (1.001, 1.002, 1.005, 1.01, 1.02, 1.03, 1.05),
        adaptive_ess_target: float = 0.6,
        resample_ess_threshold: float = 0.5,
        score_mode: str = "turn_normalized",
        weight_mode: str = "whole_power",
        reasoning_alpha: float = 1.0,
        action_alpha: float = 1.2,
        feedback_beta: float = 0.0,
        sampling_seed: int = 20260902,
        **kwargs: Any,
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {sorted(MODES)}")
        if score_mode not in SCORE_MODES:
            raise ValueError(f"score_mode must be one of {sorted(SCORE_MODES)}")
        if weight_mode not in WEIGHT_MODES:
            raise ValueError(f"weight_mode must be one of {sorted(WEIGHT_MODES)}")
        if reasoning_alpha <= 0 or action_alpha <= 0:
            raise ValueError("phase alphas must be positive")
        if feedback_beta < 0:
            raise ValueError("feedback_beta must be nonnegative")
        self._mode = mode
        self._particle_count = int(particle_count)
        self._lookahead_horizon = int(lookahead_horizon)
        self._fixed_alpha = float(fixed_alpha)
        self._alpha_candidates = tuple(float(value) for value in adaptive_alpha_candidates)
        self._adaptive_target = float(adaptive_ess_target)
        self._resample_threshold = float(resample_ess_threshold)
        self._score_mode = score_mode
        self._weight_mode = weight_mode
        self._reasoning_alpha = float(reasoning_alpha)
        self._action_alpha = float(action_alpha)
        self._feedback_beta = float(feedback_beta)
        # Keep the actual proposal temperature in diagnostics.  The value is
        # forwarded to DualLogprobProposalLLM by _init_llm, so recording a
        # hard-coded default here would make otherwise matched runs look
        # different from their configured proposal distribution.
        self._proposal_temperature = float(kwargs.get("temperature", 0.5) or 0.5)
        self._sampling_seed = int(sampling_seed)
        self._rng = random.Random(sampling_seed)
        self._environment: AgentBayEnvironment | None = None
        self._planning_step = 0
        self._environment_calls = 0
        self._resampling_events = 0
        self._diagnostics: list[dict[str, Any]] = []
        self._resample_images: list[str] = []
        super().__init__(*args, **kwargs)

    @staticmethod
    def name() -> str:
        return "online-power-smc"

    def version(self) -> str:
        return "2026.09.29.2"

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
        # The default is compatible with the stock Qwen3.6 SGLang server.
        # Patched servers can opt in explicitly in llm_kwargs.
        sglang_dual_logprobs = bool(options.pop("sglang_dual_logprobs", False))
        return DualLogprobProposalLLM(
            model_name=model_name,
            api_base=api_base or "",
            tokenizer_path=tokenizer_path,
            alpha=1.01,
            proposal_temperature=temperature or 0.5,
            mcmc_steps=0,
            block_count=1,
            max_tokens=max_tokens,
            collect_rollout_details=collect_rollout_details,
            sglang_dual_logprobs=sglang_dual_logprobs,
            **options,
        )

    async def setup(self, environment: Any) -> None:
        if not isinstance(environment, AgentBayEnvironment):
            raise TypeError("Online Power-SMC requires AgentBayEnvironment")
        if self._record_terminal_session:
            raise ValueError("record_terminal_session must be false for branch snapshots")
        self._environment = environment
        await super().setup(environment)

    def _seed(self, depth: int, index: int) -> int:
        value = f"{self._sampling_seed}\0{self._planning_step}\0{depth}\0{index}"
        return int.from_bytes(hashlib.sha256(value.encode()).digest()[:8], "big") % (2**31 - 1)

    def _record_diagnostic(self, record: dict[str, Any]) -> None:
        self._diagnostics.append(record)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        with (self.logs_dir / "online_power_smc_diagnostics.jsonl").open(
            "a", encoding="utf-8"
        ) as handle:
            handle.write(json.dumps(record) + "\n")

    async def _make_branch_session(
        self,
        branch_set: AgentBayBranchSet,
        index: int,
        cwd: str,
        expected_shell_state: CanonicalShellState | None = None,
    ) -> TmuxSession:
        assert self._environment is not None
        view = AgentBayBranchEnvironmentView(self._environment, branch_set, index)
        await view.exec("rm -rf /tmp/tmux-*", user="root", timeout_sec=30)
        branch_session = TmuxSession(
            session_name=self.name(),
            environment=view,
            logging_path=PurePosixPath(f"/logs/agent/online-power-smc-{index}.pane"),
            local_asciinema_recording_path=None,
            remote_asciinema_recording_path=None,
            pane_width=self._tmux_pane_width,
            pane_height=self._tmux_pane_height,
            extra_env=self._extra_env,
            user=self._environment.default_user,
        )
        await branch_session.start()
        await branch_session.send_keys([f"cd -- {shlex.quote(cwd)}", "Enter"], min_timeout_sec=0.5)
        await branch_session.get_incremental_output()
        if expected_shell_state is None:
            await self._environment.require_branch_shell_state_equivalent(
                branch_set, index, self.name()
            )
        else:
            actual = await self._environment._capture_idle_tmux_shell_state(
                branch_set.branch_containers[index],
                self.name(),
                f"{branch_set.token}-resampled-{index}",
            )
            differing = expected_shell_state.differing_fields(actual)
            if differing:
                raise CanonicalShellStateMismatchError(
                    "resampled branch shell differs from its source; "
                    f"differing_fields={','.join(differing)}"
                )
        await branch_session.get_incremental_output()
        return branch_session

    async def _fallback_to_live_action(
        self,
        chat: Chat,
        prompt: str,
        original_instruction: str,
        session: TmuxSession,
        reason: str,
    ) -> tuple[list[Command], bool, str, str, str, LLMResponse]:
        try:
            await session.get_incremental_output()
        except Exception as exc:
            self.logger.warning("Could not drain shell-state probe output: %r", exc)
        self.logger.warning("SMC branch unavailable; continuing live: %s", reason)
        self._record_diagnostic(
            {
                "schema_version": "online-power-smc/1",
                "planning_step": self._planning_step,
                "branch_mode": "live_fallback",
                "reason": reason,
            }
        )
        return await super()._handle_llm_interaction(
            chat, prompt, original_instruction, session
        )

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

    async def _sample_particle(self, particle: Particle, depth: int, index: int) -> LLMResponse:
        return await particle.history.chat(particle.prompt, seed=self._seed(depth, index))

    def _turn_scores(self, response: LLMResponse) -> tuple[float, float, list[float], list[float]]:
        dual = (response.extra or {}).get("dual_logprobs") or {}
        base = [float(value) for value in dual.get("base_logprobs") or []]
        proposal = [float(value) for value in dual.get("proposal_logprobs") or []]
        if not base or len(base) != len(proposal):
            raise RuntimeError("dual token logprobs are missing or misaligned")
        if self._score_mode == "strict_full_score":
            return math.fsum(base), math.fsum(proposal), base, proposal
        return math.fsum(base) / len(base), math.fsum(proposal) / len(proposal), base, proposal

    def _phase_scores(
        self, response: LLMResponse
    ) -> tuple[float, float, float, float]:
        """Return (reasoning p, action p, reasoning q, action q) in log space.

        The delimiter token belongs to the reasoning phase.  If an old/custom
        backend omits the boundary metadata, treating the whole response as
        reasoning is conservative and keeps the phase experiment auditable.
        """
        dual = (response.extra or {}).get("dual_logprobs") or {}
        base = [float(value) for value in dual.get("base_logprobs") or []]
        proposal = [float(value) for value in dual.get("proposal_logprobs") or []]
        if not base or len(base) != len(proposal):
            raise RuntimeError("dual token logprobs are missing or misaligned")
        boundary = dual.get("reasoning_token_count")
        if not isinstance(boundary, int) or not 0 <= boundary <= len(base):
            boundary = len(base)
        return (
            math.fsum(base[:boundary]),
            math.fsum(base[boundary:]),
            math.fsum(proposal[:boundary]),
            math.fsum(proposal[boundary:]),
        )

    @staticmethod
    def _evidence_score(feedback: str, output: str) -> float:
        """Small, task-agnostic observable signal; never reads a verifier.

        This is intentionally bounded and only uses parser status plus the
        actual command output.  It is a selection feature, not a correctness
        checker.  The score is disabled unless ``weight_mode`` requests it.
        """
        text = f"{feedback}\n{output}".strip()
        if not text:
            return 0.0
        failure = bool(_EVIDENCE_FAILURE.search(text))
        success = bool(_EVIDENCE_SUCCESS.search(text))
        if failure and success:
            return 0.0
        if failure:
            return -0.5
        if success:
            return 0.2
        return 0.0

    async def _advance_particle(self, particle: Particle, response: LLMResponse) -> float:
        commands, complete, feedback, analysis, plan = self._parse(response)
        action = (commands, complete, feedback, analysis, plan, response)
        if particle.root_action is None:
            particle.root_action = action
            particle.root_chat = _clone_chat(particle.history)
        particle.actions.append(copy.deepcopy(commands))
        if feedback and "ERROR:" in feedback:
            output = (
                "Previous response had parsing errors:\n"
                + feedback
                + "\n\nPlease fix these issues and provide a proper "
                + self._get_error_response_type()
                + "."
            )
        else:
            _, output = await super()._execute_commands(commands, particle.session)
            self._environment_calls += len(commands)
        particle.observations.append(output)
        evidence_value = self._evidence_score(feedback, output)
        # Treat the generic observable signal as a bounded state potential.
        # Accumulating the potential itself would reward repeated successful
        # commands forever; its difference only reflects a newly observed
        # improvement or regression along a particle branch.
        evidence_score = evidence_value - particle.evidence_potential
        particle.evidence_potential = evidence_value
        if complete:
            if particle.pending_completion:
                particle.terminal = True
            else:
                particle.pending_completion = True
                particle.prompt = self._get_completion_confirmation_message(output)
        elif feedback and "WARNINGS:" in feedback:
            particle.prompt = f"Previous response had warnings:\n{feedback}\n\n{self._limit_output_length(output)}"
        else:
            particle.prompt = self._limit_output_length(output)
        return evidence_score

    def _weights(
        self, particles: Sequence[Particle]
    ) -> tuple[float | None, list[float], float, dict[str, float]]:
        if self._mode == "iid_rollout":
            weights = [1.0 / len(particles)] * len(particles)
            return None, weights, 1.0, {}
        base = [particle.cumulative_base_score for particle in particles]
        proposal = [particle.cumulative_proposal_score for particle in particles]
        if self._mode == "adaptive_power_smc" and self._weight_mode == "whole_power":
            return choose_adaptive_alpha(
                base, proposal, self._alpha_candidates, self._adaptive_target
            )
        if self._weight_mode == "whole_power":
            log_weights = [
                self._fixed_alpha * b - q
                for b, q in zip(base, proposal, strict=True)
            ]
        else:
            log_weights = [
                self._reasoning_alpha * particle.cumulative_reasoning_base_score
                + self._action_alpha * particle.cumulative_action_base_score
                - particle.cumulative_reasoning_proposal_score
                - particle.cumulative_action_proposal_score
                + self._feedback_beta * particle.cumulative_evidence_score
                for particle in particles
            ]
        weights = normalize_log_weights(log_weights)
        return self._fixed_alpha, weights, effective_sample_size(weights) / len(weights), {}

    async def _clone_resampled_branches(
        self,
        branch_set: AgentBayBranchSet,
        particles: Sequence[Particle],
        selected: Sequence[int],
    ) -> tuple[list[Particle], list[TmuxSession]]:
        """Clone selected child snapshots into the fixed N branch slots."""
        assert self._environment is not None
        token = uuid.uuid4().hex[:12]
        source_images: dict[int, str] = {}
        source_cwds: dict[int, str] = {}
        source_states: dict[int, CanonicalShellState] = {}
        for source in sorted(set(selected)):
            container = branch_set.branch_containers[source]
            source_states[source] = await self._environment._capture_idle_tmux_shell_state(
                container, self.name(), f"{token}-source-{source}"
            )
            await particles[source].session.get_incremental_output()
            source_cwds[source] = source_states[source].cwd
        for source in sorted(set(selected)):
            container = branch_set.branch_containers[source]
            image = f"harbor-smc-resample-{token}-{source}:latest"
            commit = await self._environment._vm_exec(
                f"sudo docker commit --pause=true {shlex.quote(container)} {shlex.quote(image)}",
                timeout_sec=600,
            )
            if commit.return_code != 0:
                raise RuntimeError(f"resample snapshot failed for particle {source}")
            source_images[source] = image
            self._resample_images.append(image)
        names = " ".join(shlex.quote(name) for name in branch_set.branch_containers)
        removed = await self._environment._vm_exec(f"sudo docker rm -f {names}", timeout_sec=120)
        if removed.return_code != 0:
            raise RuntimeError("failed to replace particle containers during resampling")
        for target, source in enumerate(selected):
            name = branch_set.branch_containers[target]
            run = await self._environment._vm_exec(
                f"sudo docker run -d --name {shlex.quote(name)} --network "
                f"{shlex.quote(branch_set.network_mode)} -it --restart no "
                f"{shlex.quote(source_images[source])}",
                timeout_sec=120,
            )
            if run.return_code != 0:
                raise RuntimeError(f"failed to create resampled particle {target}")
        session_results = await asyncio.gather(
            *(
                self._make_branch_session(
                    branch_set,
                    target,
                    source_cwds[source],
                    expected_shell_state=source_states[source],
                )
                for target, source in enumerate(selected)
            ),
            return_exceptions=True,
        )
        session_error = next(
            (item for item in session_results if isinstance(item, BaseException)),
            None,
        )
        if session_error is not None:
            raise session_error
        sessions = [item for item in session_results if isinstance(item, TmuxSession)]
        clones: list[Particle] = []
        for target, source in enumerate(selected):
            clone = copy.copy(particles[source])
            clone.particle_id = f"p{self._planning_step}-r{self._resampling_events}-{target}"
            clone.ancestor_id = particles[source].particle_id
            clone.branch_index = target
            clone.env = sessions[target].environment
            clone.session = sessions[target]
            clone.history = _clone_chat(particles[source].history)
            clone.actions = copy.deepcopy(particles[source].actions)
            clone.observations = list(particles[source].observations)
            clone.base_logprobs = copy.deepcopy(particles[source].base_logprobs)
            clone.proposal_logprobs = copy.deepcopy(particles[source].proposal_logprobs)
            clone.selected_alpha_history = list(particles[source].selected_alpha_history)
            clone.root_action = particles[source].root_action
            clone.root_chat = (
                _clone_chat(particles[source].root_chat) if particles[source].root_chat else None
            )
            clone.cumulative_log_weight = 0.0
            clone.cumulative_base_score = 0.0
            clone.cumulative_proposal_score = 0.0
            clone.cumulative_reasoning_base_score = 0.0
            clone.cumulative_action_base_score = 0.0
            clone.cumulative_reasoning_proposal_score = 0.0
            clone.cumulative_action_proposal_score = 0.0
            clone.cumulative_evidence_score = 0.0
            clones.append(clone)
        return clones, sessions

    async def _cleanup(self, branch_set: AgentBayBranchSet) -> None:
        assert self._environment is not None
        await self._environment.discard_branch_set(branch_set)
        if self._resample_images:
            images = " ".join(shlex.quote(image) for image in self._resample_images)
            await self._environment._vm_exec(
                f"sudo docker rmi -f {images} 2>/dev/null || true", timeout_sec=120
            )
            self._resample_images.clear()

    async def _handle_llm_interaction(
        self,
        chat: Chat,
        prompt: str,
        original_instruction: str = "",
        session: TmuxSession | None = None,
    ) -> tuple[list[Command], bool, str, str, str, LLMResponse]:
        if session is None or self._environment is None:
            return await super()._handle_llm_interaction(
                chat, prompt, original_instruction, session
            )
        self._planning_step += 1
        started = time.monotonic()
        try:
            branch_set = await self._environment.create_branch_set(
                self._particle_count, idle_tmux_session=self.name()
            )
        except RuntimeError as exc:
            return await self._fallback_to_live_action(
                chat, prompt, original_instruction, session, str(exc)
            )
        cwd = branch_set.canonical_shell_state.cwd if branch_set.canonical_shell_state else "/"
        all_responses: list[LLMResponse] = []
        try:
            session_results = await asyncio.gather(
                *(
                    self._make_branch_session(branch_set, index, cwd)
                    for index in range(self._particle_count)
                ),
                return_exceptions=True,
            )
            session_error = next(
                (item for item in session_results if isinstance(item, BaseException)),
                None,
            )
            if session_error is not None:
                raise session_error
            sessions = [item for item in session_results if isinstance(item, TmuxSession)]
            particles = [
                Particle(
                    particle_id=f"p{self._planning_step}-0-{index}",
                    branch_index=index,
                    env=sessions[index].environment,
                    session=sessions[index],
                    history=_clone_chat(chat),
                    prompt=prompt,
                )
                for index in range(self._particle_count)
            ]
            depth_rows: list[dict[str, Any]] = []
            for depth in range(self._lookahead_horizon):
                responses = await asyncio.gather(
                    *(
                        self._sample_particle(particle, depth, index)
                        for index, particle in enumerate(particles)
                    )
                )
                all_responses.extend(responses)
                evidence_scores = await asyncio.gather(
                    *(
                        self._advance_particle(particle, response)
                        for particle, response in zip(particles, responses, strict=True)
                    )
                )
                for particle, response, evidence_score in zip(
                    particles, responses, evidence_scores, strict=True
                ):
                    base_score, proposal_score, base_logs, proposal_logs = self._turn_scores(
                        response
                    )
                    particle.cumulative_base_score += base_score
                    particle.cumulative_proposal_score += proposal_score
                    reasoning_base, action_base, reasoning_proposal, action_proposal = (
                        self._phase_scores(response)
                    )
                    particle.cumulative_reasoning_base_score += reasoning_base
                    particle.cumulative_action_base_score += action_base
                    particle.cumulative_reasoning_proposal_score += reasoning_proposal
                    particle.cumulative_action_proposal_score += action_proposal
                    particle.cumulative_evidence_score += float(evidence_score)
                    particle.base_logprobs.append(base_logs)
                    particle.proposal_logprobs.append(proposal_logs)
                alpha, weights, ess_ratio, candidate_ess = self._weights(particles)
                for particle, weight in zip(particles, weights, strict=True):
                    particle.cumulative_log_weight = math.log(max(weight, 1e-300))
                    if alpha is not None:
                        particle.selected_alpha_history.append(alpha)
                row = {
                    "depth": depth + 1,
                    "selected_alpha": alpha,
                    "candidate_ess_ratio": candidate_ess,
                    "weights": weights,
                    "ess_ratio": ess_ratio,
                    "particle_ids": [particle.particle_id for particle in particles],
                    "ancestor_ids": [particle.ancestor_id for particle in particles],
                    "base_scores": [particle.cumulative_base_score for particle in particles],
                    "proposal_scores": [
                        particle.cumulative_proposal_score for particle in particles
                    ],
                    "reasoning_base_scores": [
                        particle.cumulative_reasoning_base_score for particle in particles
                    ],
                    "action_base_scores": [
                        particle.cumulative_action_base_score for particle in particles
                    ],
                    "evidence_scores": [
                        particle.cumulative_evidence_score for particle in particles
                    ],
                    "resampled": False,
                }
                if (
                    self._mode != "iid_rollout"
                    and ess_ratio < self._resample_threshold
                    and depth + 1 < self._lookahead_horizon
                ):
                    selected = systematic_resample(weights, self._rng)
                    busy_sources = []
                    for source in sorted(set(selected)):
                        try:
                            await self._environment._require_idle_tmux_tree(
                                branch_set.branch_containers[source], self.name()
                            )
                        except RuntimeError:
                            busy_sources.append(source)
                    if busy_sources:
                        row["resample_skipped_busy_sources"] = busy_sources
                    else:
                        self._resampling_events += 1
                        particles, sessions = await self._clone_resampled_branches(
                            branch_set, particles, selected
                        )
                        row["resampled"] = True
                        row["resampled_ancestors"] = selected
                depth_rows.append(row)
            _, final_weights, final_ess, _ = self._weights(particles)
            selected_index = self._rng.choices(range(len(particles)), weights=final_weights, k=1)[
                0
            ]
            selected = particles[selected_index]
            if selected.root_action is None or selected.root_chat is None:
                raise RuntimeError("selected particle has no root action")
            await self._cleanup(branch_set)
            _adopt_selected_chat(chat, selected.root_chat, all_responses)
            record = {
                "schema_version": "online-power-smc/1",
                "mode": self._mode,
                "score_mode": self._score_mode,
                "weight_mode": self._weight_mode,
                "reasoning_alpha": self._reasoning_alpha,
                "action_alpha": self._action_alpha,
                "feedback_beta": self._feedback_beta,
                "planning_step": self._planning_step,
                "particle_count": self._particle_count,
                "lookahead_horizon": self._lookahead_horizon,
                "proposal_temperature": self._proposal_temperature,
                "fixed_alpha": self._fixed_alpha,
                "adaptive_target": self._adaptive_target,
                "resample_threshold": self._resample_threshold,
                "branch_mode": "agentbay_snapshot_branch",
                "depths": depth_rows,
                "selected_particle_id": selected.particle_id,
                "selected_index": selected_index,
                "final_weights": final_weights,
                "final_ess_ratio": final_ess,
                "environment_calls_cumulative": self._environment_calls,
                "resampling_events_cumulative": self._resampling_events,
                "planning_wall_time_sec": time.monotonic() - started,
                "root_action_only_committed": True,
            }
            self._record_diagnostic(record)
            return selected.root_action
        except CanonicalShellStateError as exc:
            if self._environment._active_branch_set == branch_set:
                await self._environment._complete_branch_cleanup(self._cleanup(branch_set))
            return await self._fallback_to_live_action(
                chat, prompt, original_instruction, session, str(exc)
            )
        except BaseException:
            if self._environment._active_branch_set == branch_set:
                await self._environment._complete_branch_cleanup(self._cleanup(branch_set))
            raise

    async def run(self, instruction: str, environment: Any, context: AgentContext) -> None:
        try:
            await super().run(instruction, environment, context)
        finally:
            context.metadata = dict(context.metadata or {})
            context.metadata["online_power_smc"] = {
                "mode": self._mode,
                "score_mode": self._score_mode,
                "weight_mode": self._weight_mode,
                "reasoning_alpha": self._reasoning_alpha,
                "action_alpha": self._action_alpha,
                "feedback_beta": self._feedback_beta,
                "environment_calls": self._environment_calls,
                "resampling_events": self._resampling_events,
                "planning_steps": self._planning_step,
            }
