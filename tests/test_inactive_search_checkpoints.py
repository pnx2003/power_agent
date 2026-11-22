import asyncio
from types import SimpleNamespace

import pytest

from power_agent.artifact_mcmc_power import ArtifactCheckpoint, ArtifactMCMCPower
from power_agent.factorial_artifact_mcmc_power import ExactTokenTrajectoryPowerMCMC
from power_agent.sampling_cost import DecodeLedger


def setup_agent(monkeypatch):
    agent = object.__new__(ExactTokenTrajectoryPowerMCMC)
    session = SimpleNamespace(environment=object())
    agent._incumbent_session = session
    agent._incumbent_phase = 'checkpoint'
    agent._preserve_live_on_action_error = True
    agent._final_candidate_selection = False
    agent._search_disabled_reason = None
    agent._decode_ledger = DecodeLedger(1., incumbent_tokens=10, proposal_tokens=10,
                                        proposal_token_limit=20)
    agent._proposal_budget_sec = lambda: 30.
    agent._proposal_spent_sec = 10.
    agent._checkpoint_min_free_gib = 0
    calls, events = [], []

    async def cwd(environment):
        return '/live/cwd'

    async def commit(self, *args):
        calls.append('commit')
        return ArtifactCheckpoint('saved', '/live/cwd', args[-1])

    agent._cwd = cwd
    agent._event = lambda event, **details: events.append((event, details))
    monkeypatch.setattr(ArtifactMCMCPower, '_save_checkpoint', commit)
    return agent, session, calls, events


@pytest.mark.parametrize('stop', ['timeout', 'tokens', 'wall'])
def test_permanently_inactive_search_keeps_live_state_without_commit(monkeypatch, stop):
    agent, session, calls, events = setup_agent(monkeypatch)
    if stop == 'timeout':
        agent._search_disabled_reason = 'proposal_timeout_continue_incumbent'
    elif stop == 'tokens':
        agent._decode_ledger.proposal_tokens = 20
    else:
        agent._proposal_spent_sec = 30.
    checkpoint = asyncio.run(agent._save_checkpoint(None, 0, session, 7))
    assert checkpoint.image is None and checkpoint.cwd == '/live/cwd'
    assert calls == []
    assert events[-1][0] == 'checkpoint_skipped'


def test_temporary_multiplier_credit_exhaustion_keeps_future_cut_support(monkeypatch):
    agent, session, calls, _ = setup_agent(monkeypatch)
    assert agent._decode_ledger.remaining() == 0
    checkpoint = asyncio.run(agent._save_checkpoint(None, 0, session, 7))
    assert checkpoint.image == 'saved' and calls == ['commit']


def test_last_proposal_snapshot_keeps_reverse_support_when_cap_is_exhausted(monkeypatch):
    agent, _, calls, _ = setup_agent(monkeypatch)
    agent._decode_ledger.proposal_tokens = 20
    proposal_session = SimpleNamespace(environment=object())
    checkpoint = asyncio.run(agent._save_checkpoint(None, 1, proposal_session, 8))
    assert checkpoint.image == 'saved' and calls == ['commit']


def test_rollback_policy_still_gets_checkpoints(monkeypatch):
    agent, session, calls, _ = setup_agent(monkeypatch)
    agent._search_disabled_reason = 'proposal_timeout_continue_incumbent'
    agent._preserve_live_on_action_error = False
    checkpoint = asyncio.run(agent._save_checkpoint(None, 0, session, 7))
    assert checkpoint.image == 'saved' and calls == ['commit']


def test_preserved_terminal_incumbent_does_not_commit_an_unused_final_image(monkeypatch):
    agent, session, calls, events = setup_agent(monkeypatch)
    agent._exact_stop_search_on_terminal = True
    agent._retained = SimpleNamespace(turns=[SimpleNamespace(terminal=True)])
    checkpoint = asyncio.run(agent._save_checkpoint(None, 0, session, 7))
    assert checkpoint.image is None and calls == []
    assert events[-1][1]['reason'] == 'terminal_incumbent_preserved'
