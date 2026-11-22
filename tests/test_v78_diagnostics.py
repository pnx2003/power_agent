import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from power_agent.diagnostic_experience_power import (
    DiagnosticExperienceLLM, DiagnosticExperiencePower, ReturnedTokenBudget,
    TotalDecodeExhausted, relevant_lessons,
)
from power_agent.experience_token_power import ExperienceDualLogprobLLM, ExperienceTokenPower
from scripts.run_tb21_v78_diagnostics import ARMS, build_config


def test_combined_budget_limits_actor_proposal_and_reviewer():
    budget = ReturnedTokenBudget(10)
    budget.charge(4)  # Actor.
    assert budget.allowance(8) == 6
    budget.charge(3)  # Discarded proposal remains charged.
    budget.charge(3)  # Reviewer.
    with pytest.raises(TotalDecodeExhausted):
        budget.allowance(1)


def test_backend_request_capped_and_only_new_suffix_charged(monkeypatch):
    model = object.__new__(DiagnosticExperienceLLM)
    model.returned_budget = ReturnedTokenBudget(7)
    model.returned_budget.charge(4)
    async def generate(self, prefix, maximum, usage, temperature):
        assert prefix == [1, 2, 3, 4] and maximum == 3
        return [5, 6, 7], [-1.]*3, [-1.]*3, False
    monkeypatch.setattr(ExperienceDualLogprobLLM, '_generate_suffix_at_temperature', generate)
    asyncio.run(model._generate_suffix_at_temperature([1, 2, 3, 4], 20, object(), 1.))
    assert model.returned_budget.used == 7


def test_state_retrieval_uses_observation_conditions_not_generic_actions():
    record = dict(grounded_lessons=[
        dict(condition='Python.h missing headers', action='install development headers'),
        dict(condition='SQL column alias missing', action='inspect schema')])
    assert relevant_lessons(record, 'fatal: Python.h missing') == [record['grounded_lessons'][0]]
    assert relevant_lessons(record, 'Everything completed successfully') == []


@pytest.mark.parametrize('arm', ARMS)
def test_cells_share_budget_but_disable_search_in_plain_cells(tmp_path, monkeypatch, arm):
    monkeypatch.setenv('OPENAI_API_KEY', 'offline-test')
    config = build_config(arm)
    spec = config.agents[0]
    agent = DiagnosticExperiencePower(logs_dir=tmp_path, model_name=spec.model_name, **spec.kwargs)
    assert agent._mcmc_steps == (2 if arm == 'mh' else 0)
    assert agent._fixed_alpha == (1.5 if arm == 'mh' else 1.)
    assert agent._llm.returned_budget is agent.returned_budget
    assert agent.returned_budget.limit == 65536
    assert config.n_concurrent_trials == spec.n_concurrent == 1
    assert config.retry.max_retries == 1


def test_plain_cells_keep_live_process_and_do_not_commit_after_action():
    agent = object.__new__(DiagnosticExperiencePower)
    agent.diagnostic_arm = 'guide'
    agent._retained_checkpoints = [SimpleNamespace(cwd='/app')]
    checkpoint = asyncio.run(agent._save_checkpoint(None, 0, object(), 1))
    assert checkpoint.image is None and checkpoint.cwd == '/app'


def test_reviewer_truncation_usage_is_not_free(monkeypatch):
    import power_agent.diagnostic_experience_power as module
    from power_agent.power_review import ReviewResponseError
    agent = object.__new__(DiagnosticExperiencePower)
    agent.returned_budget = ReturnedTokenBudget(100)
    agent.public_review_max_tokens = 50
    agent._llm = SimpleNamespace(model_name='offline')
    agent._retained = SimpleNamespace(turns=[])
    agent._public_reviews = 0
    agent._aux_responses = []
    agent._sampling_seed = 1
    agent._sampling_deadline = __import__('time').monotonic()+100
    agent._task_instruction = 'Build a parser.'
    agent._event = lambda *a, **k: None
    turn = SimpleNamespace(terminal=True, commands=[], terminal_output='')
    async def review(*args, **kwargs):
        assert kwargs['max_tokens'] == 50
        raise ReviewResponseError('truncated', dict(completion_tokens=50, prompt_tokens=20))
    monkeypatch.setattr(module, '_json_call', review)
    result = asyncio.run(agent._completion_review(turn))
    assert result['status'] == 'uncertain'
    assert agent.returned_budget.used == 50
    assert agent._aux_responses[0].usage.completion_tokens == 50


def test_public_review_reopens_completion_only_for_grounded_requirement(monkeypatch):
    agent = object.__new__(DiagnosticExperiencePower)
    agent.diagnostic_arm = 'feedback'
    agent._public_reviews = 0
    agent.public_review_limit = 2
    agent._event = lambda *a, **k: None
    async def advance(self, turn, session, pending, **kwargs):
        turn.observation = 'observed live output'
        turn.pending_completion_after = True
        turn.terminal = True
        return turn.observation, True, True
    async def review(turn):
        return dict(status='needs_work', findings=[dict(requirement_quote_verified=True,
                    requirement_quote='exact numeric tolerance', evidence='mismatch')])
    monkeypatch.setattr(ExperienceTokenPower, '_advance_turn_in_branch', advance)
    agent._completion_review = review
    turn = SimpleNamespace(commands=[], timeout_occurred=False, complete=True, sample_id=1)
    observation, pending, terminal = asyncio.run(agent._advance_turn_in_branch(turn, object(), False))
    assert not turn.complete and not pending and not terminal and not turn.terminal
    assert 'mismatch' in observation
