import asyncio
from types import SimpleNamespace

from power_agent.artifact_mcmc_power import ArtifactCheckpoint, ArtifactMCMCPower
from tests.test_cumulative_mcmc_power import turn


def test_live_terminal_survives_slot_reuse_and_final_selection(monkeypatch):
    agent = object.__new__(ArtifactMCMCPower)
    terminal = turn(7, complete=True)
    terminal.terminal = True
    checkpoints = [ArtifactCheckpoint('root', '/app', 0),
                   ArtifactCheckpoint(None, '/app', 7)]
    agent._final_candidate_selection = True
    agent._completed_candidates = []
    agent._completed_candidate_limit = 4
    agent._saved_live_containers = set()
    agent._live_images = {0: 'root', 1: 'root'}
    agent._stage = 1
    agent._selector_timeout_sec = 10
    agent._seed = lambda *args: 1
    agent._event = lambda *args, **kwargs: None
    branches = SimpleNamespace(branch_containers=('left', 'right'))
    worlds = {'left': {'process': 'working-service', 'paused': False},
              'right': {'process': 'wrong-service', 'paused': False}}

    async def command(command, **kwargs):
        parts = command.split()
        if 'inspect' in parts:
            return str(worlds[parts[-1]]['paused']).lower()
        if 'rename' in parts:
            worlds[parts[-1]] = worlds.pop(parts[-2])
        elif 'rm' in parts:
            worlds.pop(parts[-1], None)
        else:
            raise AssertionError(command)
        return ''

    async def pause(name):
        worlds[name]['paused'] = True

    async def select(*args, **kwargs):
        return {'selected_candidate': 'completed-7', 'reason': 'visible service evidence'}, {}

    agent._command = command
    agent._environment = SimpleNamespace(_pause_branch_parent=pause)
    monkeypatch.setattr('power_agent.artifact_mcmc_power.select_candidate', select)
    agent._retain = lambda turns, checkpoints, index: setattr(agent, '_retained_index', index)
    model = SimpleNamespace(model_name='test')

    async def exercise():
        agent._archive_completed([terminal], checkpoints, live_index=0)
        assert len(agent._completed_candidates) == 1
        await agent._preserve_completed_live_slot(branches, 0)
        archived = agent._completed_candidates[0]['live_container']
        assert 'left' not in worlds
        assert worlds[archived] == {'process': 'working-service', 'paused': True}
        worlds['left'] = {'process': 'replacement', 'paused': False}
        agent._retained = SimpleNamespace(turns=[turn(8)])
        agent._retained_index = 1
        await agent._select_completed(SimpleNamespace(_model=model), 'task', branches, 'host', [])
        assert agent._retained_index == 0
        assert worlds['left']['process'] == 'working-service'
        assert worlds['right']['process'] == 'wrong-service'
        assert not agent._saved_live_containers

    asyncio.run(exercise())


def test_evicted_live_candidate_releases_container_without_touching_kept_candidate():
    agent = object.__new__(ArtifactMCMCPower)
    agent._saved_live_containers = {'archived-old', 'archived-kept'}
    agent._completed_candidates = [dict(
        live_container='archived-kept', live_image='root',
        checkpoints=[ArtifactCheckpoint(None, '/app', 9)])]
    agent._live_images = {0: 'root'}
    agent._checkpoint_images = {'root'}
    commands = []

    async def command(value):
        commands.append(value)

    agent._command = command
    asyncio.run(agent._collect_checkpoints([]))
    assert commands == ['sudo docker rm -f archived-old']
    assert agent._saved_live_containers == {'archived-kept'}


def test_fork_restores_pending_tmux_prefix_between_agent_turns():
    agent = object.__new__(ArtifactMCMCPower)
    agent._completed_candidates = []
    agent._live_images = {}
    agent._event = lambda *args, **kwargs: None
    session = SimpleNamespace(_tmux_prefix_pending=False)

    async def command(*args, **kwargs):
        return ''

    async def open_session(*args):
        return session

    agent._command = command
    agent._open_session = open_session
    branches = SimpleNamespace(branch_containers=('left', 'right'), network_mode='bridge')
    checkpoint = ArtifactCheckpoint('prefix-image', '/app', 3, tmux_prefix_pending=True)
    restored = asyncio.run(agent._fork_checkpoint(branches, 1, checkpoint, 'host'))
    assert restored._tmux_prefix_pending is True
