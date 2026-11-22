import asyncio
import json
import logging
import random
from pathlib import Path
from types import SimpleNamespace

import pytest
from harbor.agents.terminus_2.terminus_2 import Terminus2
from pnx.canonical_shell_state import CanonicalShellStateError

from power_agent.online_power_smc import (
    OnlinePowerSMCTerminus,
    choose_adaptive_alpha,
    effective_sample_size,
    normalize_log_weights,
    systematic_resample,
)


def test_uniform_weights_have_full_ess() -> None:
    weights = normalize_log_weights([0.0] * 8)
    assert weights == pytest.approx([0.125] * 8)
    assert effective_sample_size(weights) == pytest.approx(8.0)


def test_adaptive_alpha_uses_reward_blind_scores_and_lower_tie_break() -> None:
    alpha, weights, ratio, table = choose_adaptive_alpha(
        [-1.0, -2.0, -3.0],
        [-1.0, -2.0, -3.0],
        [1.01, 1.001],
        1.0,
    )
    assert alpha == 1.001
    assert sum(weights) == pytest.approx(1.0)
    assert ratio == pytest.approx(table["1.001"])


def test_systematic_resampling_preserves_particle_count_and_ancestry() -> None:
    selected = systematic_resample([0.7, 0.1, 0.1, 0.1], random.Random(7))
    assert len(selected) == 4
    assert all(0 <= index < 4 for index in selected)
    assert selected.count(0) >= 2


def test_evidence_score_is_bounded_and_does_not_reward_mixed_output() -> None:
    assert OnlinePowerSMCTerminus._evidence_score("", "passed") == pytest.approx(0.2)
    assert OnlinePowerSMCTerminus._evidence_score("ERROR: failed", "passed") == pytest.approx(0.0)
    assert OnlinePowerSMCTerminus._evidence_score("", "permission denied") == pytest.approx(-0.5)
    assert OnlinePowerSMCTerminus._evidence_score("", "invalid input") == pytest.approx(0.0)


def test_phase_scores_use_original_token_boundary() -> None:
    response = type(
        "Response",
        (),
        {
            "extra": {
                "dual_logprobs": {
                    "base_logprobs": [-1.0, -2.0, -3.0],
                    "proposal_logprobs": [-0.5, -1.5, -2.5],
                    "reasoning_token_count": 2,
                }
            }
        },
    )()
    agent = object.__new__(OnlinePowerSMCTerminus)
    assert agent._phase_scores(response) == pytest.approx((-3.0, -3.0, -2.0, -2.5))


@pytest.mark.parametrize(
    "failure,after_snapshot",
    [
        (RuntimeError("branch snapshot requires an idle shell"), False),
        (CanonicalShellStateError("incumbent Bash did not produce canonical state"), True),
    ],
)
def test_shell_state_failures_continue_on_live_branch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    failure: RuntimeError,
    after_snapshot: bool,
) -> None:
    branch_set = SimpleNamespace(canonical_shell_state=SimpleNamespace(cwd="/app"))
    calls = []

    class Environment:
        _active_branch_set = None

        async def create_branch_set(self, count, *, idle_tmux_session):
            assert count == 3
            assert idle_tmux_session == "online-power-smc"
            if not after_snapshot:
                raise failure
            self._active_branch_set = branch_set
            return branch_set

        async def _complete_branch_cleanup(self, work):
            return await work

    async def make_session(*args):
        raise failure

    async def cleanup(self, selected_branch_set):
        assert selected_branch_set is branch_set
        calls.append("cleanup")
        self._environment._active_branch_set = None

    async def drain():
        calls.append("drain")

    async def live_action(self, chat, prompt, original_instruction, session):
        calls.append(("live", chat, prompt, original_instruction, session))
        return "live result"

    monkeypatch.setattr(OnlinePowerSMCTerminus, "_make_branch_session", make_session)
    monkeypatch.setattr(OnlinePowerSMCTerminus, "_cleanup", cleanup)
    monkeypatch.setattr(Terminus2, "_handle_llm_interaction", live_action)
    agent = object.__new__(OnlinePowerSMCTerminus)
    agent._environment = Environment()
    agent._particle_count = 3
    agent._planning_step = 0
    agent._diagnostics = []
    agent.logs_dir = tmp_path
    agent.logger = logging.getLogger("test-online-power-smc-fallback")
    session = SimpleNamespace(get_incremental_output=drain)

    result = asyncio.run(agent._handle_llm_interaction("chat", "prompt", "instruction", session))

    assert result == "live result"
    assert calls == (["cleanup"] if after_snapshot else []) + [
        "drain", ("live", "chat", "prompt", "instruction", session)
    ]
    assert agent._diagnostics[-1]["branch_mode"] == "live_fallback"
    assert agent._diagnostics[-1]["reason"] == str(failure)
    record = json.loads((tmp_path / "online_power_smc_diagnostics.jsonl").read_text())
    assert record == agent._diagnostics[-1]
