import asyncio
import json
import math
import shlex
import shutil
import subprocess
from types import SimpleNamespace

import pytest
from harbor.agents.terminus_2.terminus_2 import Terminus2
from harbor.llms.chat import Chat
from pnx.agentbay_env import AgentBayTransportError

from power_agent.artifact_mcmc_power import (
    PROCESS_SCAN_AWK,
    ArtifactCheckpoint,
    ArtifactMCMCPower,
    InvalidActionGenerationError,
    SamplingBudgetExhausted,
    UnrestorableTurnError,
    checkpoint_log_acceptance,
    length_normalized_log_acceptance,
)
from power_agent.incremental_mcmc_power_smc import IncompleteGenerationError, MCMCState
from power_agent.power_repetition import RepetitionStep, repetition_matches
from power_agent.power_kernel import token_mass_cut_probabilities
from tests.test_cumulative_mcmc_power import turn


def test_process_inventory_tolerates_exited_processes_without_losing_live_ones(tmp_path):
    first = tmp_path / 'first-status'
    first.write_text('Name:\tbash\nState:\tS (sleeping)\nPid:\t10\nPPid:\t1\n')
    second = tmp_path / 'second-status'
    second.write_text('Name:\tpython3\nState:\tR (running)\nPid:\t11\nPPid:\t10\n')
    result = subprocess.run(['awk', PROCESS_SCAN_AWK, str(first),
                             str(tmp_path / 'already-exited'), str(second)],
                            capture_output=True, text=True, check=True)
    assert result.stdout.splitlines() == ['10 1 S bash', '11 10 R python3']
    assert not result.stderr


def test_process_inventory_discards_partial_scan_and_retries_esrch():
    agent = object.__new__(ArtifactMCMCPower)
    events = []
    agent._event = lambda event, **kw: events.append((event, kw))
    results = iter([
        SimpleNamespace(return_code=2, stdout='20\n1 0 S bash\n',
                        stderr='awk: read error (No such process)'),
        SimpleNamespace(return_code=0, stdout='21\n1 0 S bash\n11 1 S qemu\n',
                        stderr=''),
    ])

    async def execute(*args, **kwargs):
        return next(results)

    session = SimpleNamespace(environment=SimpleNamespace(exec=execute))
    rows = asyncio.run(agent._process_rows(session))
    assert rows == [['1', '0', 'S', 'bash'], ['11', '1', 'S', 'qemu']]
    assert session._artifact_observer_pid == 21
    assert events[0][0] == 'process_inventory_retry'


@pytest.mark.parametrize('stderr,expected_calls', [
    ('awk: read error (No such process)', 3), ('Permission denied', 1),
])
def test_process_inventory_never_uses_failed_scan_as_idle(stderr, expected_calls):
    agent = object.__new__(ArtifactMCMCPower)
    agent._event = lambda *args, **kwargs: None
    calls = []

    async def execute(*args, **kwargs):
        calls.append(1)
        return SimpleNamespace(return_code=2, stdout='20\n', stderr=stderr)

    session = SimpleNamespace(environment=SimpleNamespace(exec=execute))
    with pytest.raises(RuntimeError, match='Could not inspect pane processes'):
        asyncio.run(agent._process_rows(session))
    assert len(calls) == expected_calls
    assert not hasattr(session, '_artifact_observer_pid')


def test_policy_token_mass_cuts_exclude_observations_and_bucket_busy_turns():
    turns = [turn(1), turn(2), turn(3), turn(4)]
    lengths = [10, 30, 20, 40]
    for item, length in zip(turns, lengths, strict=True):
        item.response.completion_token_ids = list(range(length))
        item.observation = 'tool result ' * 10000
    assert token_mass_cut_probabilities(turns, [0, 1, 2, 3]) == pytest.approx(
        {0: 0.1, 1: 0.3, 2: 0.2, 3: 0.4})
    # No snapshots at boundaries 1 and 2: their policy tokens belong to the
    # previous restorable boundary, while observation size remains irrelevant.
    assert token_mass_cut_probabilities(turns, [0, 3]) == pytest.approx(
        {0: 0.6, 3: 0.4})


@pytest.mark.parametrize('penalty', [0.0, 3.0])
def test_restricted_cut_kernel_satisfies_detailed_balance(penalty):
    paths = [('e',), ('a', 'e'), ('b', 'e'), ('a', 'a', 'e'),
             ('a', 'b', 'e'), ('b', 'a', 'e'), ('b', 'b', 'e')]

    def probability(path, start=0, proposal=False):
        value = 1.0
        for i in range(start, len(path)):
            distribution = ({'e': 0.3, 'a': 0.4, 'b': 0.3} if i < 2 else {'e': 1.0})
            value *= (distribution[path[i]] ** 2 / sum(p ** 2 for p in distribution.values())
                      if proposal else distribution[path[i]])
        return value

    def cuts(path):
        return [i for i in range(len(path)) if i == 0 or path[i - 1] == 'a']

    def state(path):
        return MCMCState([turn(i) for i in range(len(path))],
                         math.log(probability(path)), math.log(probability(path, proposal=True)))

    def repeats(path):
        return len(repetition_matches([
            RepetitionStep(i, (f'query-{symbol}',), f'result-{symbol}', '/app', '/app',
                           True, True, complete=symbol == 'e')
            for i, symbol in enumerate(path)
        ]))

    def transition(a, b):
        proposal = sum(probability(b, start=k, proposal=True) / len(cuts(a))
                       for k in cuts(a) if k < len(b) and a[:k] == b[:k])
        ratio = checkpoint_log_acceptance(state(a), state(b), 2, len(cuts(a)), len(cuts(b)),
                                         repetition_penalty=penalty,
                                         current_repetitions=repeats(a), proposed_repetitions=repeats(b))
        return proposal * min(1, math.exp(ratio))

    for a in paths:
        for b in paths:
            assert probability(a) ** 2 * math.exp(-penalty * repeats(a)) * transition(a, b) == pytest.approx(
                probability(b) ** 2 * math.exp(-penalty * repeats(b)) * transition(b, a))


@pytest.mark.parametrize('penalty, expected_ids', [(0.0, [1, 3]), (3.0, [1, 2])])
def test_live_mh_penalty_changes_selection_without_changing_logprobs(
        tmp_path, monkeypatch, penalty, expected_ids):
    agent, env, executed, loaded, events = make_agent(tmp_path, monkeypatch)
    agent._max_episodes = 2
    agent._repetition_penalty = penalty
    propose = agent._propose_next_turn

    async def repeated_proposal(*args):
        item = await propose(*args)
        label = 'a' if item.sample_id in [1, 3] else 'b'
        item.commands = [SimpleNamespace(keystrokes=f'query-{label}')]
        item.terminal_output = f'result-{label}'
        return item

    agent._propose_next_turn = repeated_proposal
    selected = asyncio.run(agent._sample_cumulative('root', Chat(object())))
    decision = next(e for e in events if e['event'] == 'proposal')
    assert decision['current_base'] == decision['proposed_base'] == pytest.approx(-0.2)
    assert decision['current_proposal'] == decision['proposed_proposal'] == pytest.approx(-0.2)
    assert decision['power_log_acceptance_ratio'] == pytest.approx(0)
    assert decision['log_acceptance_ratio'] == pytest.approx(-penalty)
    assert decision['current_repetition_matches'] == []
    assert decision['proposed_repetition_matches'][0]['sample_id'] == 3
    assert [item.sample_id for item in selected.turns] == env.selected == expected_ids


def make_agent(tmp_path, monkeypatch, *, cut=1, fail_call=None, worse=False, dirty=False,
               failure_type=RuntimeError):
    agent = object.__new__(ArtifactMCMCPower)
    for key, value in dict(logs_dir=tmp_path, _stage=0, _block_size=2,
                           _max_episodes=4, _mcmc_steps=1, _fixed_alpha=2,
                           _proposal_temperature=0.5, _sampling_seed=7,
                           _sampling_budget_sec=60, _speculative_environment_calls=0,
                           _sampling_boundary_reserve_sec=0, _defer_mcmc_while_busy=False,
                           _diagnostics=[], _score_mode='strict_full_score',
                           _session=SimpleNamespace(),
                           _block_num=None, _length_normalize_scores=False,
                           _proposal_timeout_sec=300, _proposal_budget_fraction=1,
                           _recent_cut_probability=0.9, _recent_cut_limit=4).items():
        setattr(agent, key, value)
    agent._rng = SimpleNamespace(randrange=lambda n: min(cut, n - 1), random=lambda: 0.5)
    branches = SimpleNamespace(token='test', snapshot_image='root', branch_containers=('left', 'right'))
    worlds = {0: [], 1: []}
    saved = {'root': []}
    executed, loaded, events = [], [], []

    async def create(*args, **kwargs):
        env._active_branch_set = branches
        return branches

    async def noop(*args, **kwargs):
        pass

    async def hostname(*args):
        return 'task'

    async def cwd(*args):
        return '/app'

    env = SimpleNamespace(_container_name='task', _active_branch_set=None,
                          create_branch_set=create, _inspect_branch_parent_hostname=hostname,
                          _pause_branch_parent=noop, _unpause_branch_parent=noop,
                          discard_branch_set=noop)
    agent._environment = env
    agent._event = lambda event, **values: events.append(dict(event=event, **values))
    calls = 0

    async def propose(chat, prompt, seed):
        nonlocal calls
        calls += 1
        if calls == fail_call and not dirty:
            raise failure_type('generation failed')
        item = turn(calls, score=-1000 if worse and calls > 2 else -0.1)
        item.input_prompt = prompt
        return item

    async def advance(item, session, pending):
        executed.append(item.sample_id)
        worlds[session].append(item.sample_id)
        if item.sample_id == fail_call and dirty:
            raise failure_type('tool failed after modifying files')
        return item.observation, item.pending_completion_after, item.terminal

    async def save(branches, index, session, sample_id):
        image = f'saved-{sample_id}'
        saved[image] = list(worlds[index])
        return ArtifactCheckpoint(image, '/app', sample_id)

    async def open_session(branches, index, cwd):
        return index

    async def fork(branches, index, checkpoint, hostname):
        loaded.append(checkpoint.sample_id)
        worlds[index] = list(saved[checkpoint.image])
        return index

    async def promote(branches, index):
        env.selected = list(worlds[index])
        env._active_branch_set = None

    for name, fn in dict(_cwd=cwd, _open_session=open_session,
                         _propose_next_turn=propose, _advance_turn_in_branch=advance,
                         _save_checkpoint=save, _fork_checkpoint=fork,
                         _promote=promote, _collect_checkpoints=noop).items():
        monkeypatch.setattr(agent, name, fn)
    return agent, env, executed, loaded, events


def test_reuses_saved_prefix_without_executing_it(tmp_path, monkeypatch):
    agent, env, executed, loaded, events = make_agent(tmp_path, monkeypatch)
    chat = Chat(object())
    selected = asyncio.run(agent._sample_cumulative('root', chat))
    ids = [t.sample_id for t in selected.turns]
    assert env.selected == ids
    assert loaded == [1, 1]
    assert executed.count(1) == 1
    assert len(executed) == len(set(executed))
    assert chat.total_output_tokens == len(executed) * 2
    stages = [e for e in events if e['event'] == 'stage_selected']
    assert stages[0]['selected_sample_ids'][1] != stages[1]['selected_sample_ids'][1]
    assert all(e['prefix_commands_reexecuted'] == 0 for e in stages)
    assert json.loads((tmp_path / 'accepted_state.json').read_text())['selected_sample_ids'] == ids


def test_rejected_candidate_does_not_change_retained_files(tmp_path, monkeypatch):
    agent, env, executed, loaded, events = make_agent(tmp_path, monkeypatch, worse=True)
    agent._max_episodes = 2
    selected = asyncio.run(agent._sample_cumulative('root', Chat(object())))
    assert [t.sample_id for t in selected.turns] == env.selected == [1, 2]
    assert executed == [1, 2, 3]
    assert not next(e for e in events if e['event'] == 'proposal')['accepted']


def test_busy_turn_is_not_a_cut_and_hastings_uses_available_cuts(tmp_path, monkeypatch):
    agent, env, executed, loaded, events = make_agent(tmp_path, monkeypatch, cut=1)
    agent._max_episodes = 2
    save = agent._save_checkpoint

    async def save_busy(branches, index, session, sample_id):
        if sample_id == 1:
            return ArtifactCheckpoint(None, '/app', sample_id)
        return await save(branches, index, session, sample_id)

    agent._save_checkpoint = save_busy
    selected = asyncio.run(agent._sample_cumulative('root', Chat(object())))
    proposal = next(e for e in events if e['event'] == 'proposal')
    assert loaded == [0]
    assert executed == [1, 2, 3, 4]
    assert proposal['current_cut_points'] == [0]
    assert proposal['proposed_cut_points'] == [0, 1]
    assert proposal['log_acceptance_ratio'] == pytest.approx(-0.6931471805599453)
    assert env.selected == [t.sample_id for t in selected.turns]


def test_busy_incumbent_survives_rejected_candidate_without_restore(tmp_path, monkeypatch):
    agent, env, executed, loaded, _ = make_agent(tmp_path, monkeypatch, worse=True)
    agent._max_episodes = 2

    async def busy(branches, index, session, sample_id):
        return ArtifactCheckpoint(None, '/app', sample_id)

    agent._save_checkpoint = busy
    selected = asyncio.run(agent._sample_cumulative('root', Chat(object())))
    assert [t.sample_id for t in selected.turns] == env.selected == [1, 2]
    assert loaded == [0]
    assert executed == [1, 2, 3, 4]
    assert json.loads((tmp_path / 'accepted_state.json').read_text())['live_state_required']


def test_pane_work_includes_background_children_but_not_zombies():
    agent = object.__new__(ArtifactMCMCPower)

    async def execute(command, **kwargs):
        output = ('10\n' if command.startswith('tmux') else
                  '99\n10 1 S bash\n11 10 S apt-get\n12 11 S worker\n'
                  '13 10 Z dead\n20 1 S tmux\n21 20 S cat\n')
        return SimpleNamespace(return_code=0, stdout=output, stderr='')

    session = SimpleNamespace(environment=SimpleNamespace(exec=execute))
    assert [p['pid'] for p in asyncio.run(agent._pane_work(session))] == [11, 12]


def test_busy_save_does_not_commit_an_incomplete_filesystem(tmp_path, monkeypatch):
    agent, _, _, _, events = make_agent(tmp_path, monkeypatch)

    async def work(session):
        return [{'pid': 11, 'command': 'apt-get', 'state': 'S'}]

    agent._pane_work = work
    session = SimpleNamespace(environment=None)
    checkpoint = asyncio.run(ArtifactMCMCPower._save_checkpoint(agent, None, 0, session, 1))
    assert checkpoint.image is None
    assert events[-1]['event'] == 'checkpoint_deferred'


def test_strict_busy_save_fails_closed(tmp_path, monkeypatch):
    agent, _, _, _, _ = make_agent(tmp_path, monkeypatch)
    agent._require_restorable_turns = True

    async def work(session):
        return [{'pid': 11, 'command': 'apt-get', 'state': 'S'}]

    agent._pane_work = work
    session = SimpleNamespace(environment=None)
    with pytest.raises(UnrestorableTurnError, match='live process state'):
        asyncio.run(ArtifactMCMCPower._save_checkpoint(
            agent, None, 0, session, 1))


def test_restorable_wait_without_local_cap_uses_sampling_deadline(monkeypatch):
    agent = object.__new__(ArtifactMCMCPower)
    agent._sampling_deadline = 4_000.0
    agent._branch_idle_wait_timeout_sec = 5_000.0
    agent._restorable_turn_timeout_sec = None
    agent._restorable_poll_interval_sec = 5.0
    events = []
    agent._event = lambda event, **values: events.append(
        dict(event=event, **values))

    async def no_sleep(_seconds):
        return None

    async def no_work(_session):
        return []

    monkeypatch.setattr('power_agent.artifact_mcmc_power.time.monotonic',
                        lambda: 100.0)
    monkeypatch.setattr('power_agent.artifact_mcmc_power.asyncio.sleep', no_sleep)
    agent._pane_work = no_work

    result = asyncio.run(agent._wait_for_restorable_turn(
        SimpleNamespace(), [{'pid': 11, 'command': 'python3', 'state': 'R'}]))

    assert result == []
    assert events[0]['event'] == 'restorable_turn_wait_started'
    assert events[0]['timeout_sec'] == 3_900.0
    assert events[-1]['event'] == 'restorable_turn_ready'


def test_detached_daemon_is_not_mistaken_for_a_completed_step():
    agent = object.__new__(ArtifactMCMCPower)

    async def execute(command, **kwargs):
        output = ('10\n' if command.startswith('tmux') else
                  '31\n1 0 S bash\n10 1 S bash\n11 1 S qemu\n20 1 S tmux\n'
                  '30 1 S sh\n31 30 R awk\n')
        return SimpleNamespace(return_code=0, stdout=output, stderr='')

    session = SimpleNamespace(environment=SimpleNamespace(exec=execute),
                              _artifact_baseline_pids={1, 10, 20})
    assert [p['pid'] for p in asyncio.run(agent._pane_work(session))] == [11]


@pytest.mark.skipif(shutil.which('tmux') is None, reason='tmux required')
def test_real_long_command_remains_live_until_its_artifact_is_complete(tmp_path):
    agent = object.__new__(ArtifactMCMCPower)
    socket = str(tmp_path / 'tmux.sock')
    prefix = ['tmux', '-S', socket]
    marker = tmp_path / 'completed.txt'
    subprocess.run(prefix + ['new-session', '-d', '-s', agent.name(),
                             'bash --noprofile --norc'], check=True)

    async def execute(command, **kwargs):
        if command.startswith('tmux '):
            command = 'tmux -S ' + shlex.quote(socket) + command[4:]
        process = await asyncio.create_subprocess_shell(
            command, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        out, err = await process.communicate()
        return SimpleNamespace(return_code=process.returncode, stdout=out.decode(), stderr=err.decode())

    async def check():
        session = SimpleNamespace(environment=SimpleNamespace(exec=execute))
        subprocess.run(prefix + ['send-keys', '-t', agent.name(),
                                  f'sleep 2; echo complete > {shlex.quote(str(marker))}', 'Enter'], check=True)
        await asyncio.sleep(0.2)
        assert await agent._pane_work(session)
        assert not marker.exists()
        await asyncio.sleep(2)
        assert not await agent._pane_work(session)
        assert marker.read_text().strip() == 'complete'

    try:
        asyncio.run(check())
    finally:
        subprocess.run(prefix + ['kill-server'], check=True)


@pytest.mark.parametrize('dirty', [False, True])
def test_failed_candidate_keeps_incumbent_and_charges_generated_tokens(tmp_path, monkeypatch, dirty):
    agent, env, executed, _, events = make_agent(tmp_path, monkeypatch, fail_call=3, dirty=dirty)
    chat = Chat(object())
    selected = asyncio.run(agent._sample_cumulative('root', chat))
    assert [t.sample_id for t in selected.turns] == env.selected
    assert len(selected.turns) == 4 and selected.turns[0].sample_id == 1
    assert 3 not in env.selected
    assert agent._stop_reason == 'max_turns'
    assert chat.total_output_tokens == 2 * len(executed)
    assert next(event for event in events if event['event'] == 'proposal_failed')['reason'] == 'RuntimeError'
    assert agent._sampling_error is None


def test_failed_extension_restores_last_saved_files_not_partial_tool_writes(tmp_path, monkeypatch):
    agent, env, _, loaded, events = make_agent(tmp_path, monkeypatch, fail_call=2, dirty=True)
    selected = asyncio.run(agent._sample_cumulative('root', Chat(object())))
    assert [t.sample_id for t in selected.turns] == env.selected == [1]
    assert loaded == [1]
    assert events[-1]['exception_type'] == 'RuntimeError'


def test_no_candidate_before_failure_is_not_reported_as_completed(tmp_path, monkeypatch):
    agent, env, _, _, _ = make_agent(tmp_path, monkeypatch, fail_call=1)

    async def discard(branches):
        env._active_branch_set = None

    env.discard_branch_set = discard
    with pytest.raises(RuntimeError, match='generation failed'):
        asyncio.run(agent._sample_cumulative('root', Chat(object())))
    assert not hasattr(env, 'selected')


def test_budget_expiry_delivers_retained_state(tmp_path, monkeypatch):
    agent, env, _, _, _ = make_agent(tmp_path, monkeypatch)
    original = agent._propose_next_turn
    count = 0

    async def propose(*args):
        nonlocal count
        count += 1
        if count == 3:
            await asyncio.sleep(10)
        return await original(*args)

    agent._propose_next_turn = propose
    agent._sampling_budget_sec = 0.3
    selected = asyncio.run(agent._sample_cumulative('root', Chat(object())))
    assert [t.sample_id for t in selected.turns] == env.selected == [1, 2]
    assert agent._stop_reason == 'TimeoutError'


@pytest.mark.parametrize('failure', [RuntimeError, asyncio.CancelledError])
def test_checkpoint_interruption_keeps_completed_turn_and_live_files(tmp_path, monkeypatch, failure):
    agent, env, _, loaded, events = make_agent(tmp_path, monkeypatch)
    save = agent._save_checkpoint

    async def interrupted_save(branches, index, session, sample_id):
        if sample_id == 2:
            raise failure('commit interrupted')
        return await save(branches, index, session, sample_id)

    agent._save_checkpoint = interrupted_save
    if failure is asyncio.CancelledError:
        with pytest.raises(failure):
            asyncio.run(agent._sample_cumulative('root', Chat(object())))
    else:
        asyncio.run(agent._sample_cumulative('root', Chat(object())))
        assert agent._sampling_error['message'] == 'commit interrupted'
    assert [t.sample_id for t in agent._retained.turns] == env.selected == [1, 2]
    assert not loaded
    assert agent._retained_checkpoints[-1].image is None
    assert any(e.get('reason') == 'checkpoint_interrupted_after_execution' for e in events)
    assert not any(e['event'] == 'interrupted_extension_rollback' for e in events)


def test_interrupted_empty_poll_does_not_roll_back_busy_prefix_to_root(tmp_path, monkeypatch):
    agent, env, _, loaded, events = make_agent(tmp_path, monkeypatch)
    propose = agent._propose_next_turn
    advance = agent._advance_turn_in_branch

    async def propose_poll(*args):
        item = await propose(*args)
        if item.sample_id == 2:
            item.commands[0].keystrokes = ''
        return item

    async def interrupted_poll(item, session, pending):
        if item.sample_id == 2:
            raise TimeoutError('empty wait interrupted')
        return await advance(item, session, pending)

    async def save_busy(branches, index, session, sample_id):
        return ArtifactCheckpoint(None, '/app', sample_id)

    agent._propose_next_turn = propose_poll
    agent._advance_turn_in_branch = interrupted_poll
    agent._save_checkpoint = save_busy
    selected = asyncio.run(agent._sample_cumulative('root', Chat(object())))
    assert [t.sample_id for t in selected.turns] == env.selected == [1]
    assert not loaded
    assert any(e['event'] == 'interrupted_poll_kept_live' for e in events)
    assert not any(e['event'] == 'interrupted_extension_rollback' for e in events)


def test_busy_scheduling_continues_incumbent_then_resumes_whole_history_mh(tmp_path, monkeypatch):
    agent, env, executed, loaded, events = make_agent(tmp_path, monkeypatch)
    agent._defer_mcmc_while_busy = True
    save = agent._save_checkpoint

    async def save_busy(branches, index, session, sample_id):
        if sample_id <= 2:
            return ArtifactCheckpoint(None, '/app', sample_id)
        return await save(branches, index, session, sample_id)

    agent._save_checkpoint = save_busy
    selected = asyncio.run(agent._sample_cumulative('root', Chat(object())))
    assert executed[:4] == [1, 2, 3, 4]
    assert loaded == [3]
    stages = [e for e in events if e['event'] == 'stage_selected']
    assert stages[0]['mh_attempts'] == 0
    assert stages[0]['acceptance_rate'] is None
    assert stages[1]['mh_attempts'] == 1
    assert next(e for e in events if e['event'] == 'proposal')['current_cut_points'] == [0, 3]
    assert env.selected == [t.sample_id for t in selected.turns]


def test_soft_boundary_after_generation_does_not_execute_new_action(tmp_path, monkeypatch):
    agent, env, executed, loaded, events = make_agent(tmp_path, monkeypatch)
    propose = agent._propose_next_turn

    async def expire_after_generation(*args):
        item = await propose(*args)
        if item.sample_id == 2:
            agent._sampling_deadline = 0
        return item

    agent._propose_next_turn = expire_after_generation
    chat = Chat(object())
    selected = asyncio.run(agent._sample_cumulative('root', chat))
    assert [t.sample_id for t in selected.turns] == env.selected == executed == [1]
    assert chat.total_output_tokens == 4
    assert not loaded
    assert agent._stop_reason == SamplingBudgetExhausted.__name__
    assert any(e.get('boundary') == 'before_action' for e in events)


def test_default_turn_limit_matches_terminus_instead_of_block_times_mh(monkeypatch):
    from power_agent.cumulative_mcmc_power import CumulativeMCMCPower

    def initialize(self, *args, max_turns, **kwargs):
        self._max_episodes = max_turns

    monkeypatch.setattr(CumulativeMCMCPower, '__init__', initialize)
    assert ArtifactMCMCPower()._max_episodes == 1000000
    assert ArtifactMCMCPower(max_turns=17)._max_episodes == 17


@pytest.mark.parametrize('failure', [TimeoutError, IncompleteGenerationError, RuntimeError])
def test_publication_stops_at_retained_prefix_after_interruption(tmp_path, monkeypatch, failure):
    agent, env, executed, _, _ = make_agent(tmp_path, monkeypatch, fail_call=3, failure_type=failure)
    agent._block_size = 4
    published = []

    async def publish(self, prompt, chat, instruction):
        assert self._max_episodes == 2
        for _ in range(self._max_episodes):
            result = await self._handle_llm_interaction(chat, prompt)
            published.append(result[-1].content)
            prompt = self._published_turn.observation

    monkeypatch.setattr(Terminus2, '_run_agent_loop', publish)
    asyncio.run(agent._run_agent_loop('root', Chat(object())))
    assert published == ['response-1', 'response-2']
    assert agent._max_episodes == 4
    assert not agent._publishing
    assert agent._retained_state_published
    assert env.selected == executed == [1, 2]
    if failure is not TimeoutError:
        assert agent._sampling_error['exception_type'] == failure.__name__


def test_unrestorable_turn_is_not_published_or_scored(tmp_path, monkeypatch):
    agent, env, _, _, events = make_agent(
        tmp_path, monkeypatch, fail_call=2, dirty=True,
        failure_type=UnrestorableTurnError)

    with pytest.raises(UnrestorableTurnError, match='tool failed after modifying files'):
        asyncio.run(agent._sample_cumulative('root', Chat(object())))

    # Cleanup may promote the last complete snapshot, but the sampler must not
    # expose it as a normal scorable result for the failed task.
    assert env.selected == [1]
    assert not any(e['event'] == 'retained_state_ready_for_scoring' for e in events)


@pytest.mark.parametrize('dirty', [False, True])
def test_transport_failed_proposal_resumes_incumbent_and_does_not_count_as_mh(tmp_path, monkeypatch, dirty):
    agent, env, executed, _, events = make_agent(
        tmp_path, monkeypatch, fail_call=3, dirty=dirty, failure_type=AgentBayTransportError)
    selected = asyncio.run(agent._sample_cumulative('root', Chat(object())))
    assert len(selected.turns) == 4
    assert env.selected == [t.sample_id for t in selected.turns]
    assert len(executed) == len(set(executed))
    assert sum(e['event'] == 'proposal_failed' for e in events) == 1
    stages = [e for e in events if e['event'] == 'stage_selected']
    assert stages[0]['mh_attempts'] == 1
    assert stages[0]['proposal_failures'] == 1
    assert not any(e['event'] == 'sampling_interrupted' for e in events)


def test_transport_failed_checkpoint_preserves_turn_and_continues(tmp_path, monkeypatch):
    agent, env, executed, _, events = make_agent(tmp_path, monkeypatch)
    save = agent._save_checkpoint

    async def fail_one_save(branches, index, session, sample_id):
        if sample_id == 2:
            raise AgentBayTransportError('response lost after commit')
        return await save(branches, index, session, sample_id)

    agent._save_checkpoint = fail_one_save
    selected = asyncio.run(agent._sample_cumulative('root', Chat(object())))
    assert len(selected.turns) == 4
    assert env.selected == [t.sample_id for t in selected.turns]
    assert executed.count(2) == 1
    assert any(e.get('reason') == 'checkpoint_transport_failure' for e in events)
    assert not any(e['event'] == 'interrupted_extension_rollback' for e in events)


def test_two_failed_proposals_advance_live_incumbent(tmp_path, monkeypatch):
    agent, env, _, _, events = make_agent(tmp_path, monkeypatch)

    async def failed_fork(*args):
        raise AgentBayTransportError('fork response unavailable')

    agent._fork_checkpoint = failed_fork
    selected = asyncio.run(agent._sample_cumulative('root', Chat(object())))
    assert len(selected.turns) == 4
    assert env.selected == [t.sample_id for t in selected.turns]
    stages = [e for e in events if e['event'] == 'stage_selected']
    assert all(e['mh_attempts'] == 0 and e['proposal_failures'] == 2 for e in stages)


def test_post_action_probe_failure_does_not_invent_partial_action(tmp_path, monkeypatch):
    from power_agent.cumulative_mcmc_power import CumulativeMCMCPower
    agent, _, _, _, events = make_agent(tmp_path, monkeypatch)

    async def executed(*args):
        return False, 'completed command output'

    async def failed_probe(*args):
        raise AgentBayTransportError('probe response lost')

    monkeypatch.setattr(CumulativeMCMCPower, '_execute_turn_commands', executed)
    agent._pane_work = failed_probe
    result = asyncio.run(ArtifactMCMCPower._execute_turn_commands(agent, [], object()))
    assert result == (False, 'completed command output')
    assert agent._turn_work is None
    assert events[-1]['event'] == 'state_probe_failed'


def test_strict_post_action_probe_failure_fails_closed(tmp_path, monkeypatch):
    from power_agent.cumulative_mcmc_power import CumulativeMCMCPower
    agent, _, _, _, _ = make_agent(tmp_path, monkeypatch)
    agent._require_restorable_turns = True

    async def executed(*args):
        return False, 'completed command output'

    async def failed_probe(*args):
        raise AgentBayTransportError('probe response lost')

    monkeypatch.setattr(CumulativeMCMCPower, '_execute_turn_commands', executed)
    agent._pane_work = failed_probe
    with pytest.raises(UnrestorableTurnError, match='prove turn quiescence'):
        asyncio.run(ArtifactMCMCPower._execute_turn_commands(agent, [], object()))


def test_repeated_incomplete_generations_are_reported_not_silently_scored(tmp_path, monkeypatch):
    from power_agent.incremental_mcmc_power_smc import IncompleteGenerationError
    agent, env, executed, _, events = make_agent(tmp_path, monkeypatch)
    agent._mcmc_steps = 0
    propose = agent._propose_next_turn

    async def incomplete(*args):
        item = await propose(*args)
        item.commands = []
        item.response.extra = {'generation_status': 'length'}
        return item

    agent._propose_next_turn = incomplete
    chat = Chat(object())
    with pytest.raises(IncompleteGenerationError):
        asyncio.run(agent._sample_cumulative('root', chat))
    assert executed == []
    assert agent._retained.turns == []
    assert not hasattr(env, 'selected')
    assert chat.total_output_tokens == 4
    assert sum(e['event'] == 'generation_incomplete' for e in events) == 2


def test_discarded_generation_retries_same_context_without_step_checkpoint_or_mh(tmp_path, monkeypatch):
    agent, env, executed, loaded, events = make_agent(tmp_path, monkeypatch)
    propose = agent._propose_next_turn
    contexts = []

    async def incomplete_once(chat, prompt, seed):
        contexts.append((list(chat.messages), prompt, seed))
        item = await propose(chat, prompt, seed)
        if item.sample_id == 2:
            item.commands = []
            item.response.extra = {'generation_status': 'length'}
            item.response.completion_token_ids = [1, 2]
            chat._messages.append({'role': 'assistant', 'content': 'discarded text'})
        else:
            agent._commit_planned_response(chat, prompt, item.response)
        return item

    agent._propose_next_turn = incomplete_once
    chat = Chat(object())
    selected = asyncio.run(agent._sample_cumulative('root', chat))
    assert len(selected.turns) == 4
    assert 2 not in executed and 2 not in loaded
    assert env.selected == [t.sample_id for t in selected.turns]
    assert all(t.sample_id != 2 for t in selected.turns)
    assert contexts[1][:2] == contexts[2][:2]
    assert contexts[1][2] != contexts[2][2]
    assert chat.total_output_tokens == len(contexts) * 2
    discarded = next(e for e in events if e['event'] == 'generation_incomplete')
    assert discarded['discarded'] and discarded['agent_step'] == 1
    assert discarded['completion_token_ids'] and discarded['base_logprobs']
    for event in events:
        if event['event'] == 'proposal':
            assert 2 not in event['current_sample_ids'] + event['proposed_sample_ids']


def test_parser_invalid_generation_is_not_a_candidate_turn(tmp_path, monkeypatch):
    agent, env, executed, loaded, events = make_agent(tmp_path, monkeypatch)
    propose = agent._propose_next_turn
    contexts = []

    async def invalid_once(chat, prompt, seed):
        contexts.append((list(chat.messages), prompt, seed))
        item = await propose(chat, prompt, seed)
        if item.sample_id == 2:
            item.commands = []
            item.feedback = 'ERROR: invalid action JSON'
            chat._messages.append({'role': 'assistant', 'content': 'discarded invalid action'})
        else:
            agent._commit_planned_response(chat, prompt, item.response)
        return item

    agent._propose_next_turn = invalid_once
    selected = asyncio.run(agent._sample_cumulative('root', Chat(object())))
    assert len(selected.turns) == 4
    assert 2 not in executed and 2 not in loaded
    assert env.selected == [t.sample_id for t in selected.turns]
    assert all(t.sample_id != 2 for t in selected.turns)
    assert contexts[1][:2] == contexts[2][:2]
    assert contexts[1][2] != contexts[2][2]
    discarded = next(e for e in events if e['event'] == 'generation_invalid_action')
    assert discarded['discarded'] and discarded['agent_step'] == 1
    for event in events:
        if event['event'] == 'proposal':
            assert 2 not in event['current_sample_ids'] + event['proposed_sample_ids']


def test_repeated_parser_invalid_proposal_keeps_incumbent(tmp_path, monkeypatch):
    agent, env, executed, _, events = make_agent(tmp_path, monkeypatch)
    propose = agent._propose_next_turn

    async def invalid_pair(*args):
        item = await propose(*args)
        if item.sample_id in (3, 4):
            item.commands = []
            item.feedback = 'ERROR: invalid action JSON'
        return item

    agent._propose_next_turn = invalid_pair
    selected = asyncio.run(agent._sample_cumulative('root', Chat(object())))
    assert len(selected.turns) == 4
    assert env.selected == [t.sample_id for t in selected.turns]
    assert not {3, 4} & set(executed)
    failed = next(e for e in events if e['event'] == 'proposal_failed')
    assert failed['reason'] == InvalidActionGenerationError.__name__
    assert failed['current_sample_ids'] == [1, 2]
    for event in events:
        if event['event'] == 'proposal':
            assert not {3, 4} & set(event['current_sample_ids'] + event['proposed_sample_ids'])


def test_incomplete_proposal_keeps_incumbent_and_costs_but_not_invalid_turns(tmp_path, monkeypatch):
    agent, env, executed, _, events = make_agent(tmp_path, monkeypatch)
    propose = agent._propose_next_turn

    async def failed_pair(*args):
        item = await propose(*args)
        if item.sample_id in (3, 4):
            item.commands = []
            item.response.extra = {'generation_status': 'length'}
        return item

    agent._propose_next_turn = failed_pair
    chat = Chat(object())
    selected = asyncio.run(agent._sample_cumulative('root', chat))
    assert len(selected.turns) == 4 and env.selected == [t.sample_id for t in selected.turns]
    assert not {3, 4} & set(executed)
    assert chat.total_output_tokens == (len(executed) + 2) * 2
    failed = next(e for e in events if e['event'] == 'proposal_failed')
    assert failed['current_sample_ids'] == [1, 2]
    stage = next(e for e in events if e['event'] == 'stage_selected')
    assert stage['mh_attempts'] == 1 and stage['proposal_failures'] == 1


def test_repeated_incomplete_extension_preserves_last_completed_action(tmp_path, monkeypatch):
    from power_agent.incremental_mcmc_power_smc import IncompleteGenerationError
    agent, env, executed, _, events = make_agent(tmp_path, monkeypatch)
    agent._mcmc_steps = 0
    propose = agent._propose_next_turn

    async def incomplete_after_action(*args):
        item = await propose(*args)
        if item.sample_id > 1:
            item.commands = []
            item.response.extra = {'generation_status': 'length'}
        return item

    agent._propose_next_turn = incomplete_after_action
    chat = Chat(object())
    selected = asyncio.run(agent._sample_cumulative('root', chat))
    assert executed == env.selected == [1]
    assert chat.total_output_tokens == 6
    assert [t.sample_id for t in selected.turns] == [1]
    assert agent._sampling_error['exception_type'] == IncompleteGenerationError.__name__


@pytest.mark.parametrize('failure,dirty', [(IncompleteGenerationError, False), (RuntimeError, True)])
def test_interrupted_agent_publishes_then_remote_scores_retained_files(tmp_path, monkeypatch, failure, dirty):
    from harbor.models.task.verifier_mode import VerifierEnvironmentMode
    from harbor.trial.single_step import SingleStepTrial
    from pnx import remote_scoring
    from power_agent.cumulative_mcmc_power import CumulativeMCMCPower

    agent, env, _, _, _ = make_agent(
        tmp_path, monkeypatch, fail_call=2, failure_type=failure, dirty=dirty)
    env._score_before_artifact_collection = True
    context = SimpleNamespace(metadata={'cumulative_mcmc_power': {}})
    order = []

    async def base_run(self, instruction, environment, context):
        await self._run_agent_loop('root', Chat(object()), instruction)

    async def publish(self, prompt, chat, instruction):
        for _ in range(self._max_episodes):
            await self._handle_llm_interaction(chat, prompt)
            prompt = self._published_turn.observation
        order.append('published')

    async def run_agent():
        await agent.run('task', env, context)

    async def logs():
        order.append('logs')

    async def verify(trial):
        assert env.selected == [1]
        details = context.metadata['cumulative_mcmc_power']
        assert details['sampler_stop_reason'] == failure.__name__
        assert details['sampler_error']['exception_type'] == failure.__name__
        assert details['retained_state_published']
        order.append('score')

    async def artifacts(**kwargs):
        assert (tmp_path / 'result.json').exists()
        order.append('artifacts')

    async def stop():
        order.append('stop')

    monkeypatch.setattr(CumulativeMCMCPower, 'run', base_run)
    monkeypatch.setattr(Terminus2, '_run_agent_loop', publish)
    monkeypatch.setattr(SingleStepTrial, '_run', base_run)
    monkeypatch.setattr(SingleStepTrial, '_run_verifier', verify)
    monkeypatch.setattr(remote_scoring, 'resolve_task_verifier_mode', lambda _: VerifierEnvironmentMode.SHARED)
    remote_scoring.install_remote_scoring()
    trial = SimpleNamespace(
        agent_environment=env, task=SimpleNamespace(config=None),
        logger=SimpleNamespace(info=lambda _: None),
        paths=SimpleNamespace(result_path=tmp_path / 'result.json'),
        result=SimpleNamespace(model_dump_json=lambda **_: json.dumps(context.metadata)),
        _run_agent=run_agent, _upload_agent_logs=logs,
        _collect_artifacts=artifacts, _stop_agent_environment=stop,
            )
    trial._run_verifier = lambda: SingleStepTrial._run_verifier(trial)
    asyncio.run(SingleStepTrial._run(trial))
    assert order == ['published', 'logs', 'score', 'artifacts', 'stop']


def test_length_normalized_acceptance_uses_suffix_scores_and_fixed_scale():
    current = MCMCState([turn(0)], -100.0, -120.0)
    proposed = MCMCState([turn(0)], -200.0, -240.0)
    # The explicit suffix scores are equal per token.  Large shared/prefix
    # cumulative scores must not affect the decision.
    ratio = length_normalized_log_acceptance(
        current, proposed, 2.0, 2, 2, 1000, 2000,
        reference_tokens=200,
        current_base_score=-100.0, current_proposal_score=-120.0,
        proposed_base_score=-200.0, proposed_proposal_score=-240.0,
    )
    assert ratio == pytest.approx(0.0)


def test_promotion_failure_does_not_return_a_scorable_state(tmp_path, monkeypatch):
    agent, env, _, _, _ = make_agent(tmp_path, monkeypatch, fail_call=2)

    async def failed_promote(*args):
        raise AgentBayTransportError('promotion unavailable')

    agent._promote = failed_promote
    with pytest.raises(AgentBayTransportError, match='promotion unavailable'):
        asyncio.run(agent._sample_cumulative('root', Chat(object())))
    assert not hasattr(env, 'selected')
