import asyncio
from types import SimpleNamespace

import pytest
from harbor.llms.chat import Chat

from power_agent.artifact_mcmc_power import ArtifactMCMCPower, ArtifactCheckpoint
from tests.test_artifact_mcmc_power import make_agent
from tests.test_cumulative_mcmc_power import turn


def test_rejected_complete_candidate_is_available_to_final_selector(tmp_path, monkeypatch):
    agent, env, _, _, events = make_agent(tmp_path, monkeypatch, worse=True)
    agent._max_episodes = 2
    agent._final_candidate_selection = True
    agent._completed_candidate_limit = 4
    agent._selector_timeout_sec = 1
    propose = agent._propose_next_turn

    async def finish(*args):
        item = await propose(*args)
        item.terminal = item.sample_id >= 2
        return item

    async def choose(model, task, candidates, **kwargs):
        assert {item['candidate_id'] for item in candidates} == {'incumbent', 'completed-3'}
        return {'selected_candidate': 'completed-3', 'reason': 'observed evidence'}, {
            'prompt_tokens': 50, 'completion_tokens': 10}

    agent._propose_next_turn = finish
    monkeypatch.setattr('power_agent.artifact_mcmc_power.select_candidate', choose)
    chat = Chat(SimpleNamespace(model_name='test'))
    selected = asyncio.run(agent._sample_cumulative('task', chat))
    assert not next(event for event in events if event['event'] == 'proposal')['accepted']
    assert env.selected == [item.sample_id for item in selected.turns] == [1, 3]
    assert chat.total_output_tokens == 16  # Three generations plus the independent selector.
    assert agent._completed_candidate_count == 2
    assert agent._final_selection['selected_candidate'] == 'completed-3'


def test_checkpoint_cleanup_keeps_archived_final_files_only():
    agent = object.__new__(ArtifactMCMCPower)
    agent._checkpoint_images = {'root', 'archived', 'stale', 'current'}
    agent._live_images = {0: 'current'}
    agent._completed_candidates = [{'checkpoints': [ArtifactCheckpoint('root', '/app', 0),
                                                   ArtifactCheckpoint('archived', '/app', 1)]}]
    commands = []

    async def execute(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(return_code=0)

    agent._environment = SimpleNamespace(_vm_exec=execute)
    asyncio.run(agent._collect_checkpoints([ArtifactCheckpoint('current', '/app', 2)]))
    assert agent._checkpoint_images == {'archived', 'current'}
    assert 'archived' not in commands[0]


def test_semantically_duplicate_completed_candidates_are_not_archived_twice(tmp_path):
    agent = object.__new__(ArtifactMCMCPower)
    agent._final_candidate_selection = True
    agent._completed_candidate_limit = 8
    agent._completed_candidates = []
    agent._completed_candidate_count = 0
    agent._completed_candidate_unique_count = 0
    events = []
    agent._event = lambda event, **values: events.append(dict(event=event, **values))
    first, duplicate = turn(1), turn(2)
    first.terminal = duplicate.terminal = True
    first.commands[0].keystrokes = duplicate.commands[0].keystrokes = 'touch /app/result.txt'
    agent._archive_completed([first], [ArtifactCheckpoint('root', '/app', 0),
                                        ArtifactCheckpoint('one', '/app', 1)])
    agent._archive_completed([duplicate], [ArtifactCheckpoint('root', '/app', 0),
                                            ArtifactCheckpoint('two', '/app', 2)])
    assert agent._completed_candidate_count == 2
    assert agent._completed_candidate_unique_count == 1
    assert len(agent._completed_candidates) == 1
    assert any(event['event'] == 'completed_candidate_duplicate' for event in events)


def test_interrupted_action_continues_with_live_files_instead_of_old_snapshot(tmp_path, monkeypatch):
    agent, env, _, loaded, events = make_agent(tmp_path, monkeypatch, fail_call=2, dirty=True)
    agent._preserve_live_on_action_error = True
    agent._mcmc_steps = 0

    class Session(int):
        async def get_incremental_output(self):
            return 'The second action already wrote its file.'

    async def open_session(branches, index, cwd):
        return Session(index)

    agent._open_session = open_session
    selected = asyncio.run(agent._sample_cumulative('task', Chat(object())))
    assert env.selected == [item.sample_id for item in selected.turns] == [1, 2, 3, 4]
    assert loaded == []
    assert 'already wrote' in selected.turns[1].observation
    assert agent._execution_errors[0]['exception_type'] == 'RuntimeError'
    assert not any(event['event'] == 'interrupted_extension_rollback' for event in events)


def test_incumbent_gets_more_format_retries_without_executing_invalid_turns(tmp_path, monkeypatch):
    agent, env, executed, _, events = make_agent(tmp_path, monkeypatch)
    agent._incumbent_generation_attempts = 6
    agent._max_episodes = 1
    agent._mcmc_steps = 0
    propose = agent._propose_next_turn

    async def invalid_three_times(*args):
        item = await propose(*args)
        if item.sample_id <= 3:
            item.feedback = 'ERROR: malformed JSON'
        return item

    agent._propose_next_turn = invalid_three_times
    asyncio.run(agent._sample_cumulative('task', Chat(object())))
    assert executed == env.selected == [4]
    assert sum(event['event'] == 'generation_invalid_action' for event in events) == 3


def test_slow_proposals_stop_without_consuming_the_incumbent_budget(tmp_path, monkeypatch):
    agent, env, executed, _, events = make_agent(tmp_path, monkeypatch)
    agent._proposal_timeout_sec = 0.01
    propose = agent._propose_next_turn

    async def slow_proposal(*args):
        item = await propose(*args)
        if item.sample_id in (3, 4):
            await asyncio.sleep(0.1)
        return item

    agent._propose_next_turn = slow_proposal
    selected = asyncio.run(agent._sample_cumulative('task', Chat(object())))
    failures = [event for event in events if event['event'] == 'proposal_failed']
    assert len(failures) == 2 and all(event['reason'] == 'TimeoutError' for event in failures)
    assert len(selected.turns) == 4 and 3 not in executed and 4 not in executed
    assert env.selected == [item.sample_id for item in selected.turns]
