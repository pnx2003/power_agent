import asyncio
import time
from types import SimpleNamespace

import pytest

from power_agent.artifact_mcmc_power import ArtifactCheckpoint
from power_agent.factorial_artifact_mcmc_power import ExactPolicyState, ExactTokenTrajectoryPowerMCMC
from power_agent.budgeted_agent_token_power import BudgetedAgentTokenPower
from power_agent.incremental_mcmc_power_smc import IncompleteGenerationError
from power_agent.power_mh_kernel import repetitive_token_tail
from power_agent.sampling_cost import DecodeLedger
from scripts.audit_power_mh_math import matrix_report
from scripts.run_tb21_v69_agent_token_power import build_config


def test_boundary_mixture_keeps_variable_length_mh_balance():
    report = matrix_report(2, .1, scale_by_length=True, boundary_probability=.5)
    assert report['detailed_balance_max_error'] < 1e-14
    assert report['stationarity_tv'] < 1e-14


def test_periodic_tail_stops_degenerate_loops_but_allows_diverse_code():
    assert repetitive_token_tail([17] * 256)
    assert repetitive_token_tail([1, 7, 8, 9] * 64)
    assert repetitive_token_tail(([1, 7, 8] * 86)[-256:])
    assert not repetitive_token_tail(list(range(256)))
    assert not repetitive_token_tail([1, 7] * 80)
    assert not repetitive_token_tail([1] * 256, 0)


def test_proposal_credit_and_absolute_limit_both_apply():
    ledger = DecodeLedger(.5, proposal_token_limit=10)
    ledger.charge(8, True)
    assert ledger.remaining() == 4
    ledger.charge(30, True)
    assert ledger.remaining() == 10
    ledger.charge(10, False)
    ledger.charge(1000, True)
    assert not ledger.allows(1)


def test_capped_proposal_is_charged_and_rejected_before_any_action():
    agent = object.__new__(ExactTokenTrajectoryPowerMCMC)
    agent._decode_ledger = DecodeLedger()
    agent._proposal_temperature = .8
    agent._exact_reject_capped_proposals = True
    agent._require_sampling_budget = lambda _: None
    agent._event = lambda *args, **kwargs: None

    async def generate(**kwargs):
        return SimpleNamespace(completion_token_ids=[1] * 5,
                               extra={'generation_status': 'length'})

    async def budget(coro, label):
        return await coro

    agent._run_with_sampling_budget = budget
    agent._context_for_state = lambda *args: (SimpleNamespace(
        messages=[], _model=SimpleNamespace(max_tokens=5, continue_action_response=generate)),
        'prompt', False)
    state = ExactPolicyState([], [ArtifactCheckpoint('root', '/', 0)])
    with pytest.raises(IncompleteGenerationError, match='executable action'):
        asyncio.run(agent._extend_exact_state(state, 5, 1, object(), object(), 'prompt', 1, [], False))
    assert agent._decode_ledger.proposal_tokens == 5


@pytest.mark.parametrize('arm', ['lean', 'review'])
def test_v69_config_builds_agent_and_exposes_hybrid_semantics(tmp_path, monkeypatch, arm):
    monkeypatch.setenv('OPENAI_API_KEY', 'test-only-no-network')
    config = build_config(arm)
    a = config.agents[0]
    agent = BudgetedAgentTokenPower(logs_dir=tmp_path, model_name=a.model_name, **a.kwargs)
    assert agent._mcmc_steps == 1
    assert agent._proposal_temperature == .8
    assert agent._decode_ledger.proposal_token_limit == 32768
    assert agent._public_completion_review == (arm == 'review')
    assert 'not_exact' in agent._sampling_target()


def test_proposal_timeout_unpauses_incumbent_then_continues_to_completion():
    agent = object.__new__(ExactTokenTrajectoryPowerMCMC)
    agent._retained = SimpleNamespace(turns=[])
    agent._retained_checkpoints = [ArtifactCheckpoint('root', '/', 0)]
    agent._retained_index = agent._stage = 0
    agent._block_num = None
    agent._block_size = 3
    agent._mcmc_steps = 2
    agent._diagnostics = []
    agent._proposal_spent_sec = 0
    agent._sampling_deadline = time.monotonic() + 100
    agent._exact_continue_after_proposal_timeout = True
    agent._event = lambda *args, **kwargs: None
    agent._require_sampling_budget = lambda _: None
    agent._proposal_budget_sec = lambda: None
    agent._proposal_allowance_sec = lambda: 10
    agent._draw_exact_cut = lambda *args: (0, 1 / 3)
    agent._retain = lambda *args: None
    pauses = []
    async def pause(container): pauses.append('pause')
    async def unpause(container): pauses.append('unpause')
    agent._environment = SimpleNamespace(_pause_branch_parent=pause, _unpause_branch_parent=unpause)
    async def fork(*args): raise TimeoutError('proposal-only deadline')
    agent._fork_checkpoint = fork
    async def extend(state, *args):
        turn = SimpleNamespace(terminal=agent._stage == 2, sample_id=agent._stage,
                               input_prompt='prompt', base_logprobs=[-1.] * 3,
                               proposal_logprobs=[-1.] * 3, seed=1,
                               response=SimpleNamespace(completion_token_ids=[1, 2, 3]))
        return ExactPolicyState([turn], agent._retained_checkpoints)
    agent._extend_incumbent_exact_state = extend
    branches = SimpleNamespace(branch_containers=['incumbent', 'proposal'])
    asyncio.run(agent._search_saved(branches, SimpleNamespace(_model=object()),
                                   'prompt', 'task', object(), []))
    assert pauses == ['pause', 'unpause']
    assert agent._diagnostics[-1]['terminal']
    assert agent._search_disabled_reason == 'proposal_timeout_continue_incumbent'


def test_terminal_incumbent_does_not_start_proposal():
    agent = object.__new__(ExactTokenTrajectoryPowerMCMC)
    agent._retained = SimpleNamespace(turns=[])
    agent._retained_checkpoints = [ArtifactCheckpoint('root', '/', 0)]
    agent._retained_index = agent._stage = 0
    agent._block_num = None
    agent._block_size = 3
    agent._mcmc_steps = 2
    agent._diagnostics = []
    agent._exact_stop_search_on_terminal = True
    agent._event = lambda *args, **kwargs: None
    agent._retain = lambda *args: None
    async def extend(state, *args):
        return ExactPolicyState([SimpleNamespace(terminal=True, sample_id=1,
            response=SimpleNamespace(completion_token_ids=[1, 2, 3]))], state.checkpoints)
    agent._extend_incumbent_exact_state = extend
    asyncio.run(agent._search_saved(object(), SimpleNamespace(_model=object()),
                                   'prompt', 'task', object(), []))
    assert agent._diagnostics[-1]['mh_attempts'] == 0


@pytest.mark.parametrize('status,findings', [
    ('uncertain', []), ('complete', []),
    ('needs_work', [{'requirement_quote_verified': False}]),
])
def test_public_review_does_not_rewrite_for_missing_or_ungrounded_evidence(status, findings):
    agent = object.__new__(BudgetedAgentTokenPower)
    agent._public_completion_review = True
    agent._retained = SimpleNamespace(turns=[SimpleNamespace(sample_id=1)])
    agent._retained_checkpoints = [ArtifactCheckpoint('saved', '/', 1)]
    agent._retained_index = 0
    agent._sampling_deadline = time.monotonic() + 100
    agent._sampling_boundary_reserve_sec = 1200
    agent._completion_repair_budget_sec = 900
    agent._completion_repair_rounds = 1
    agent._event = lambda *args, **kwargs: None
    async def assess(*args): return {'status': status, 'findings': findings}
    agent._assess = assess
    # No fork, repair, or candidate switch should be needed in these cases.
    asyncio.run(agent._select_completed(SimpleNamespace(_model=object()), 'task', object(), 'host', []))
    assert agent._repair_rounds_used == 0
    assert agent._final_selection['selected_candidate'] == 'incumbent'
