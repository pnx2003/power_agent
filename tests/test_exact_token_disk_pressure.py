import asyncio
from types import SimpleNamespace

import pytest

from power_agent.artifact_mcmc_power import ArtifactCheckpoint, ArtifactMCMCPower
from power_agent.factorial_artifact_mcmc_power import ExactTokenTrajectoryPowerMCMC


def agent_with_storage(free_gib, monkeypatch):
    agent = object.__new__(ExactTokenTrajectoryPowerMCMC)
    agent._checkpoint_min_free_gib = 20.0
    commands = []
    events = []
    remaining = iter(free_gib)

    async def command(text, timeout=120):
        commands.append(text)
        if text.startswith('df -Pk'):
            return str(int(next(remaining) * 1024 * 1024))
        return ''

    async def cwd(environment):
        return '/workspace'

    async def original(self, branches, index, session, sample_id):
        commands.append('snapshot')
        return ArtifactCheckpoint('snapshot:latest', '/workspace', sample_id)

    agent._command = command
    agent._cwd = cwd
    agent._event = lambda event, **details: events.append((event, details))
    monkeypatch.setattr(ArtifactMCMCPower, '_save_checkpoint', original)
    return agent, commands, events


def test_checkpoint_prunes_only_unused_host_artifacts_then_defers_when_disk_is_low(monkeypatch):
    agent, commands, events = agent_with_storage([10, 11], monkeypatch)
    checkpoint = asyncio.run(agent._save_checkpoint(None, 0, SimpleNamespace(environment=None), 42))
    assert checkpoint.image is None
    assert commands == [
        "df -Pk / | awk 'NR==2 {print $4}'",
        'sudo docker image prune -f',
        'sudo apt-get clean',
        "df -Pk / | awk 'NR==2 {print $4}'",
    ]
    assert events[-1] == ('checkpoint_deferred', {
        'sample_id': 42, 'branch_index': 0, 'reason': 'vm_disk_pressure',
        'free_gib': 11.0, 'min_free_gib': 20.0,
    })


@pytest.mark.parametrize('free_gib,prunes', [([25], False), ([10, 25], True)])
def test_checkpoint_stays_forkable_with_enough_space(monkeypatch, free_gib, prunes):
    agent, commands, events = agent_with_storage(free_gib, monkeypatch)
    checkpoint = asyncio.run(agent._save_checkpoint(None, 0, SimpleNamespace(environment=None), 7))
    assert checkpoint.image == 'snapshot:latest'
    assert ('sudo docker image prune -f' in commands) is prunes
    assert commands[-1] == 'snapshot'
    assert not any(event == 'checkpoint_deferred' for event, _ in events)
