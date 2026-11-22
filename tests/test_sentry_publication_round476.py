import asyncio
from types import SimpleNamespace as State

import pytest

from power_agent.code_recipe_sampling_round157 import CodeRecipeAgent
from power_agent.cumulative_mcmc_power import CumulativeMCMCPower
from power_agent.tb21_sentry_paper_round400 import SentryTerminalAgent


def publication(monkeypatch, public, guidance):
    monkeypatch.setattr(CodeRecipeAgent, '_handle_llm_interaction',
                        CumulativeMCMCPower._handle_llm_interaction)
    agent = object.__new__(SentryTerminalAgent)
    restored = public + '\n\n' + guidance
    previous = State(observation=restored, response=State(extra={
        'sentry_transition': dict(observation_without_guidance=public, guidance=guidance)}))
    following = State(input_prompt=restored, commands=[], complete=False,
                      feedback='', analysis='Continue', plan='Write files', response=State())
    agent._selected_state = State(turns=[previous, following])
    agent._publishing = True
    agent._publish_index = 1
    agent._trajectory_steps = [State(observation=State(results=[State(content=public)]))]
    committed = []
    agent._commit_planned_response = lambda chat, prompt, response: committed.append(prompt)
    return agent, restored, committed


@pytest.mark.parametrize('public', [
    'New Terminal Output:\nlegacy source\n',
    'Previous response had warnings:\nWARNINGS: command duration\n\nsource\n',
    'Current terminal state:\nfiles created\n\nAre you sure you want to mark the task as complete?',
])
def test_guidance_survives_native_publication(monkeypatch, public):
    agent, restored, committed = publication(monkeypatch, public, '[SENTRY SOFT REPAIR]\nImplement the plan.')
    asyncio.run(agent._handle_llm_interaction(None, public + '\n\n'))
    assert committed == [restored]
    assert agent._publish_index == 2
    assert agent._trajectory_steps[-1].observation.results[0].content == restored


def test_changed_terminal_output_is_still_rejected(monkeypatch):
    agent, _, committed = publication(monkeypatch, 'original terminal output', 'repair guidance')
    with pytest.raises(RuntimeError, match='changed the public observation'):
        asyncio.run(agent._handle_llm_interaction(None, 'different terminal output'))
    assert not committed


def test_next_policy_context_is_still_checked(monkeypatch):
    agent, _, committed = publication(monkeypatch, 'terminal output', 'repair guidance')
    agent._selected_state.turns[1].input_prompt = 'a different policy context'
    with pytest.raises(RuntimeError, match='changed the policy context'):
        asyncio.run(agent._handle_llm_interaction(None, 'terminal output'))
    assert not committed
