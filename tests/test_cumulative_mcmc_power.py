import asyncio
import math
import shlex
import subprocess
import types

import pytest
from harbor.agents.terminus_2.terminus_2 import Command
from harbor.llms.base import LLMResponse
from harbor.llms.chat import Chat
from harbor.models.metric import UsageInfo

from power_agent.cumulative_mcmc_power import (
    CumulativeMCMCPower,
    RecordedActionTurn,
    suffix_log_acceptance,
)
from power_agent.incremental_mcmc_power_smc import MCMCState


def turn(index, score=-1.0, complete=False):
    return RecordedActionTurn(
        commands=[Command(f"command-{index}", 0)], complete=complete,
        feedback="", analysis="", plan="",
        response=LLMResponse(content=f"response-{index}", model_name="test",
                             usage=UsageInfo(prompt_tokens=3, completion_tokens=2,
                                             cache_tokens=0, cost_usd=0)),
        base_logprobs=[score], proposal_logprobs=[score], sample_id=index,
        input_prompt=f"prompt-{index}", observation=f"output-{index}",
        terminal_output=f"output-{index}", pending_completion_after=complete,
    )


def test_variable_length_kernel_has_exact_power_target():
    # Enumerate all trajectories of a two-token model, including early EOS.
    paths = [("e",), ("c", "e"), ("c", "c")]
    p = {(): {"e": 0.3, "c": 0.7}, ("c",): {"e": 0.8, "c": 0.2}}
    alpha = 2

    def probability(path, proposal=False, start=0):
        result = 1.0
        for step in range(start, len(path)):
            dist = p[path[:step]]
            result *= (dist[path[step]] ** alpha / sum(v**alpha for v in dist.values())
                       if proposal else dist[path[step]])
        return result

    def state(path):
        return MCMCState([turn(i) for i in range(len(path))],
                         math.log(probability(path)), math.log(probability(path, True)))

    mass = {path: probability(path)**alpha for path in paths}
    transition = {}
    for current in paths:
        for proposed in paths:
            if current == proposed:
                continue
            proposal_probability = sum(
                probability(proposed, True, start=cut) / len(current)
                for cut in range(min(len(current), len(proposed)))
                if current[:cut] == proposed[:cut]
            )
            acceptance = min(1, math.exp(suffix_log_acceptance(state(current), state(proposed), alpha)))
            transition[current, proposed] = proposal_probability * acceptance
    for (current, proposed), value in transition.items():
        assert mass[current] * value == pytest.approx(mass[proposed] * transition[proposed, current])


def test_cumulative_stages_revise_earlier_turns_and_promote_live_state(tmp_path):
    agent = object.__new__(CumulativeMCMCPower)
    agent.logs_dir = tmp_path
    agent._stage = 0
    agent._block_size = 2
    agent._max_episodes = 4
    agent._mcmc_steps = 1
    agent._fixed_alpha = 2
    agent._proposal_temperature = 0.5
    agent._sampling_seed = 3
    agent._model_name = "test"
    agent._score_mode = "strict_full_score"
    agent._speculative_environment_calls = 0
    agent._diagnostics = []
    agent._rng = types.SimpleNamespace(randrange=lambda n: 0, random=lambda: 0.001)
    branch_set = types.SimpleNamespace(
        token="root", branch_containers=("left", "right"),
        canonical_shell_state=types.SimpleNamespace(cwd="/app"),
    )
    events, worlds, pauses = [], {}, []

    async def create(*args, **kwargs):
        env._active_branch_set = branch_set
        return branch_set

    async def hostname(*args):
        return "task"

    async def pause(name):
        pauses.append(name)

    async def root_stat(*args, **kwargs):
        return types.SimpleNamespace(return_code=0, stdout="2026-09-05 12:00:00.000000000 +0000")

    async def promote(branches, index):
        env.selected_world = list(worlds[index])
        env._active_branch_set = None

    env = types.SimpleNamespace(
        _container_name="task", _active_branch_set=None,
        _inspect_branch_parent_hostname=hostname, create_branch_set=create,
        promote_branch=promote, _pause_branch_parent=pause,
        exec=root_stat,
    )
    agent._environment = env
    agent._event = lambda event, **values: events.append((event, values))

    async def session(self, branches, index, cwd):
        worlds[index] = []
        return index

    serial = 0

    async def sample(self, chat, prompt, seed, count, session, pending, responses):
        nonlocal serial
        turns = []
        for _ in range(count):
            serial += 1
            item = turn(serial, score=-0.1)
            worlds[session].append(serial)
            turns.append(item)
            responses.append(item.response)
        return turns

    async def restore(self, turns, root_chat, root_prompt, session):
        assert turns == []
        assert worlds[session] == []
        return Chat(object()), root_prompt, False, 1

    agent._make_branch_session = types.MethodType(session, agent)
    agent._reset_branch = types.MethodType(session, agent)
    agent._sample_branch_suffix = types.MethodType(sample, agent)
    agent._restore_prefix = types.MethodType(restore, agent)
    chat = Chat(object())
    selected = asyncio.run(agent._sample_cumulative("root", chat))
    stage_rows = [values for event, values in events if event == "stage_selected"]
    assert [row["horizon"] for row in stage_rows] == [2, 4]
    assert stage_rows[0]["selected_sample_ids"][0] != stage_rows[1]["selected_sample_ids"][0]
    assert env.selected_world == [t.sample_id for t in selected.turns]
    assert len(pauses) == 2
    assert chat.total_output_tokens == serial * 2
    assert chat.messages == []
    proposals = [values for event, values in events if event == "proposal"]
    assert len(proposals) == 2
    assert all(row["accepted"] and row["replay_mismatch_steps"] == 1 for row in proposals)
    assert all(row["branch_replay_mismatches"] == 1 for row in stage_rows)


def test_restore_preserves_context_and_completion_despite_output_mismatches():
    agent = object.__new__(CumulativeMCMCPower)
    agent._stage = 2
    agent._event = lambda *args, **kwargs: None
    first, second = turn(1, complete=True), turn(2)
    calls = []

    async def advance(self, item, session, pending, **kwargs):
        calls.append(pending)
        return item.observation, item.pending_completion_after, item.terminal

    agent._advance_turn_in_branch = types.MethodType(advance, agent)
    session = types.SimpleNamespace(environment=types.SimpleNamespace(session_id="branch"))
    chat, prompt, pending, mismatches = asyncio.run(
        agent._restore_prefix([first, second], Chat(object()), "root", session)
    )
    assert calls == [False, True]
    assert mismatches == 0 and not pending and prompt == second.observation
    assert chat.messages[2] == {"role": "user", "content": first.observation}

    async def mismatch(self, item, session, pending, **kwargs):
        calls.append(pending)
        return "different output", False, False

    calls.clear()
    agent._advance_turn_in_branch = types.MethodType(mismatch, agent)
    chat, prompt, pending, mismatches = asyncio.run(
        agent._restore_prefix([first, second], Chat(object()), "root", session)
    )
    assert mismatches == 2 and calls == [False, True]
    assert not pending and prompt == second.observation
    assert chat.messages[2] == {"role": "user", "content": first.observation}


def test_publishing_uses_saved_observation_without_reexecuting_commands():
    agent = object.__new__(CumulativeMCMCPower)
    agent._publishing = True
    agent._published_turn = turn(5)
    assert asyncio.run(agent._execute_commands(agent._published_turn.commands, None)) == (False, "output-5")


def test_new_branch_restores_snapshot_root_mtime(monkeypatch, tmp_path):
    from power_agent.incremental_mcmc_power_smc import IncrementalMCMCPowerSMC

    agent = object.__new__(CumulativeMCMCPower)
    root = tmp_path / "branch-root"
    root.mkdir()
    agent._root_mtime = subprocess.check_output(["stat", "-c", "%y", str(root)], text=True).strip()
    expected_mtime = root.stat().st_mtime_ns
    # Simulate Docker inserting its runtime file after materializing a snapshot.
    (root / ".dockerenv").touch()

    async def execute(command, **kwargs):
        args = shlex.split(command)
        assert args[-1] == "/"
        args[-1] = str(root)
        result = subprocess.run(args, capture_output=True, text=True)
        return types.SimpleNamespace(return_code=result.returncode, stderr=result.stderr)

    session = types.SimpleNamespace(environment=types.SimpleNamespace(exec=execute))

    async def make(*args, **kwargs):
        return session

    monkeypatch.setattr(IncrementalMCMCPowerSMC, "_make_branch_session", make)
    assert asyncio.run(agent._make_branch_session(None, 1, "/app")) is session
    assert root.stat().st_mtime_ns == expected_mtime
