import asyncio
from collections import OrderedDict
from types import SimpleNamespace

import pytest
from harbor.agents.terminus_2.terminus_2 import Command

from power_agent.artifact_mcmc_power import ArtifactCheckpoint, ArtifactMCMCPower
from power_agent.factorial_artifact_mcmc_power import (
    ExactPolicyState,
    ExactTokenTrajectoryPowerMCMC,
)
from tests.test_cumulative_mcmc_power import turn


def test_transition_cache_requires_same_snapshot_and_command():
    agent = object.__new__(ExactTokenTrajectoryPowerMCMC)
    agent._transition_cache_size = 2
    agent._transition_cache = OrderedDict()
    before = ArtifactCheckpoint('before', '/work', 1)
    candidate = turn(2)
    candidate.commands = [Command('pip install package', 1.0)]
    key = agent._transition_cache_key(before, candidate, False)
    assert key is not None
    assert agent._transition_cache_key(
        ArtifactCheckpoint('different', '/work', 1), candidate, False) != key
    assert agent._transition_cache_key(before, candidate, True) != key
    candidate.commands = [Command('pip install other-package', 1.0)]
    assert agent._transition_cache_key(before, candidate, False) != key
    candidate.commands = [Command('pip install package', 1.0)]
    candidate.timeout_occurred = True
    agent._turn_work = []
    agent._event = lambda *args, **kwargs: None
    agent._remember_tool_transition(
        key, candidate, ArtifactCheckpoint('after', '/work', 2))
    assert not agent._transition_cache
    candidate.timeout_occurred = False
    agent._turn_work = [{'pid': 1}]
    agent._remember_tool_transition(
        key, candidate, ArtifactCheckpoint('after', '/work', 2))
    assert not agent._transition_cache


def test_interrupted_incumbent_action_retains_live_session():
    agent = object.__new__(ExactTokenTrajectoryPowerMCMC)
    agent._require_sampling_budget = lambda _: None
    agent._proposal_temperature = 0.5
    agent._transition_cache_key = lambda *args: None
    agent._turn_from_response = lambda *args: turn(1)
    agent._context_for_state = lambda *args: (
        SimpleNamespace(_model=SimpleNamespace(
            max_tokens=10,
            continue_action_response=generate,
        ), messages=[]), 'prompt', False)

    async def generate(**kwargs):
        return SimpleNamespace(
            completion_token_ids=[42], extra={'generation_status': 'complete'})

    async def with_budget(coro, label):
        return await coro

    async def interrupted_action(*args, **kwargs):
        raise RuntimeError('interrupted after action started')

    agent._run_with_sampling_budget = with_budget
    agent._advance_turn_in_branch = interrupted_action
    session = object()
    state = ExactPolicyState([], [ArtifactCheckpoint('before', '/work', 0)])
    with pytest.raises(RuntimeError, match='interrupted after action started'):
        asyncio.run(agent._extend_exact_state(
            state, 1, 0, session, SimpleNamespace(), 'prompt', 1, [], True))

    assert agent._incumbent_session is session
    assert agent._incumbent_phase == 'action'


def test_cached_images_are_retained_until_evicted_or_task_finishes(monkeypatch):
    agent = object.__new__(ExactTokenTrajectoryPowerMCMC)
    agent._transition_cache = OrderedDict([
        ('key', SimpleNamespace(checkpoint=ArtifactCheckpoint('cached', '/', 1))),
    ])
    agent._live_images = {0: 'live'}
    collected = []

    async def collect(self, checkpoints):
        collected.append([item.image for item in checkpoints])

    monkeypatch.setattr(ArtifactMCMCPower, '_collect_checkpoints', collect)
    asyncio.run(agent._collect_checkpoints([ArtifactCheckpoint('current', '/', 2)]))
    assert collected[-1] == ['current', 'cached']
    agent._live_images = {}
    asyncio.run(agent._collect_checkpoints([]))
    assert collected[-1] == []
    assert not agent._transition_cache


def test_identical_proposal_tool_call_restores_post_action_snapshot():
    agent = object.__new__(ExactTokenTrajectoryPowerMCMC)
    agent._transition_cache_size = 2
    agent._transition_cache = OrderedDict()
    agent._branches = SimpleNamespace()
    agent._exact_hostname = 'task'
    agent._sample_serial = 0
    agent._turn_work = []
    agent._incumbent_phase = 'idle'
    agent._proposal_temperature = 0.5
    agent._require_sampling_budget = lambda _: None

    async def run_with_budget(coro, label):
        return await coro

    agent._run_with_sampling_budget = run_with_budget
    events = []
    generated = []
    executed = []
    saved = []
    forked = []

    async def generate(**kwargs):
        generated.append(kwargs)
        return SimpleNamespace(completion_token_ids=[42], extra={'generation_status': 'complete'})

    def make_turn(response, prompt, seed):
        sampled = turn(len(generated), score=-float(len(generated)))
        sampled.commands = [Command('pip install package', 1.0)]
        sampled.response = response
        sampled.input_prompt = prompt
        sampled.sample_id = len(generated)
        return sampled

    async def advance(sampled, session, pending, *, execution_result=None):
        executed.append((sampled.sample_id, session, execution_result))
        sampled.terminal_output = ('installed' if execution_result is None
                                   else execution_result[1])
        sampled.observation = sampled.terminal_output
        sampled.timeout_occurred = False
        sampled.pending_completion_after = False
        sampled.terminal = False
        return sampled.observation, False, False

    async def save(branches, index, session, sample_id):
        saved.append(sample_id)
        return ArtifactCheckpoint('after-install', '/work', sample_id)

    async def fork(branches, index, checkpoint, hostname):
        forked.append(checkpoint.image)
        return 'restored-session'

    agent._context_for_state = lambda *args: (SimpleNamespace(
        _model=SimpleNamespace(max_tokens=10, continue_action_response=generate),
        messages=[]), 'prompt', False)
    agent._event = lambda event, **data: events.append((event, data))
    agent._archive_completed = lambda *args, **kwargs: None
    agent._save_checkpoint = save
    agent._fork_checkpoint = fork
    agent._advance_turn_in_branch = advance
    agent._turn_from_response = make_turn

    root = ArtifactCheckpoint('before-install', '/work', 0)
    state = ExactPolicyState([], [root])
    chat = SimpleNamespace(_model=SimpleNamespace(max_tokens=10))
    first = asyncio.run(agent._extend_exact_state(
        state, 1, 1, 'original-session', chat, 'prompt', 1, [], False))
    second = asyncio.run(agent._extend_exact_state(
        state, 1, 1, 'new-session', chat, 'prompt', 2, [], False))

    assert len(generated) == 2
    assert saved == [1]
    assert forked == ['after-install']
    assert executed == [
        (1, 'original-session', None),
        (2, 'restored-session', (False, 'installed')),
    ]
    assert first.turns[0].base_logprobs == [-1.0]
    assert second.turns[0].base_logprobs == [-2.0]
    assert second.checkpoints[-1].image == 'after-install'
    assert agent._cached_proposal_session == 'restored-session'
    assert any(event == 'tool_transition_cache_hit' for event, _ in events)


@pytest.mark.parametrize('short_length_response', [False, True])
def test_capped_response_becomes_no_action_feedback_and_continues(short_length_response):
    agent = object.__new__(ExactTokenTrajectoryPowerMCMC)
    agent._transition_cache_size = 0
    agent._transition_cache = OrderedDict()
    agent._sample_serial = 0
    agent._branches = SimpleNamespace()
    agent._proposal_temperature = 0.5
    agent._require_sampling_budget = lambda _: None
    agent._parse = lambda response: ([Command('pwd\n', 0.1)], False, '', '', '')
    agent._turn_scores = lambda response: (
        0.0, 0.0,
        [-1.0] * len(response.completion_token_ids),
        [-0.5] * len(response.completion_token_ids),
    )
    agent._event = lambda *args, **kwargs: None
    agent._archive_completed = lambda *args, **kwargs: None
    generated = []
    advanced = []
    saved = []

    async def generate(**kwargs):
        generated.append(kwargs)
        capped = len(generated) == 1
        return SimpleNamespace(
            completion_token_ids=(
                [11] if short_length_response else [11, 12]
            ) if capped else ([13, 14] if short_length_response else [13]),
            extra={'generation_status': 'length' if capped else 'complete'},
            content='', reasoning_content='unfinished' if capped else '',
        )

    async def with_budget(coro, label):
        return await coro

    async def advance(sampled, session, pending, *, execution_result=None):
        advanced.append((sampled.commands, sampled.feedback))
        sampled.observation = sampled.feedback or 'command output'
        sampled.pending_completion_after = False
        sampled.terminal = False
        return sampled.observation, False, False

    async def save(branches, index, session, sample_id):
        saved.append(sample_id)
        return ArtifactCheckpoint('after-command', '/work', sample_id)

    model = SimpleNamespace(
        max_tokens=4 if short_length_response else 2,
        continue_action_response=generate,
        tokenizer=SimpleNamespace(decode=lambda ids, **kwargs: '<think>unfinished'),
    )
    agent._context_for_state = lambda *args: (
        SimpleNamespace(_model=model, messages=[]), 'prompt', False)
    agent._run_with_sampling_budget = with_budget
    agent._advance_turn_in_branch = advance
    agent._save_checkpoint = save
    root = ArtifactCheckpoint('before', '/work', 0)

    result = asyncio.run(agent._extend_exact_state(
        ExactPolicyState([], [root]), 3, 0, object(),
        SimpleNamespace(_model=model), 'prompt', 1, [], False))

    assert len(result.turns) == 2
    assert result.partial is None
    assert result.checkpoints[1].image == root.image
    assert result.checkpoints[2].image == 'after-command'
    assert len(generated) == 2
    assert advanced[0][0] == []
    assert 'No commands were executed' in advanced[0][1]
    assert advanced[1][0][0].keystrokes == 'pwd\n'
    assert saved == [2]
