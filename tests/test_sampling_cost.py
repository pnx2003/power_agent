import asyncio
from types import SimpleNamespace

import pytest

from power_agent.sampling_cost import DecodeLedger
from power_agent.power_mh_kernel import cut_probability
from power_agent.factorial_artifact_mcmc_power import (
    ExactPolicyState, ExactTokenTrajectoryPowerMCMC, PartialPolicyTurn,
)
from power_agent.artifact_mcmc_power import ArtifactCheckpoint
from scripts.audit_power_mh_math import matrix_report
from scripts.run_tb21_v68_budgeted_token_mh import build_config


@pytest.mark.parametrize('window,probability', [(1, .1), (2, .5)])
def test_length_scaled_cut_kernel_preserves_variable_eos_target(window, probability):
    report = matrix_report(window, probability, scale_by_length=True)
    assert report['detailed_balance_max_error'] < 1e-14
    assert report['stationarity_tv'] < 1e-14


def test_length_scaled_global_moves_do_not_grow_expected_suffix_linearly():
    # Include cut zero: global support must survive even on very long traces.
    for length in (100, 1000, 10000):
        cuts = list(range(length))
        weights = [cut_probability(c, cuts, length, 100, .1, True) for c in cuts]
        assert sum(weights) == pytest.approx(1)
        assert weights[0] > 0
        expected_suffix = sum(w * (length - c) for c, w in zip(cuts, weights))
        assert expected_suffix < 56


def test_decode_credit_counts_rejected_and_failed_tokens():
    ledger = DecodeLedger(3)
    ledger.charge(10, True)
    ledger.charge(7, False)  # rejected proposal
    ledger.charge(8, False)  # failed proposal
    assert ledger.remaining() == 15
    assert ledger.allows(15)
    assert not ledger.allows(16)
    ledger.charge(15, False)
    assert ledger.proposal_tokens + ledger.incumbent_tokens == 40
    ledger.charge(5, True)
    assert ledger.remaining() == 15
    assert DecodeLedger().allows(10**9)


@pytest.mark.parametrize('retain', [True, False])
def test_partial_continuation_charges_only_new_tokens(retain):
    agent = object.__new__(ExactTokenTrajectoryPowerMCMC)
    agent._decode_ledger = DecodeLedger()
    agent._proposal_temperature = .5
    agent._require_sampling_budget = lambda _: None
    agent._event = lambda *args, **kwargs: None

    async def generate(**kwargs):
        assert kwargs['prefix_token_ids'] == [1, 2]
        assert kwargs['max_new_tokens'] == 3
        return SimpleNamespace(completion_token_ids=[1, 2, 3, 4, 5], extra={
            'generation_status': 'length', 'dual_logprobs': {
                'base_logprobs': [-1.] * 5, 'proposal_logprobs': [-.5] * 5}})

    async def run_with_budget(coro, label):
        return await coro

    agent._run_with_sampling_budget = run_with_budget
    agent._context_for_state = lambda *args: (SimpleNamespace(
        messages=[], _model=SimpleNamespace(max_tokens=20,
            continue_action_response=generate)), 'prompt', False)
    state = ExactPolicyState([], [ArtifactCheckpoint('root', '/', 0)],
        PartialPolicyTurn('prompt', [1, 2], [-1., -1.], [-.5, -.5], 1))
    result = asyncio.run(agent._extend_exact_state(
        state, 5, 0, object(), object(), 'prompt', 1, [], retain))
    assert result.partial.token_ids == [1, 2, 3, 4, 5]
    assert agent._decode_ledger.incumbent_tokens == (3 if retain else 0)
    assert agent._decode_ledger.proposal_tokens == (0 if retain else 3)


def test_exhausted_credit_never_forks_or_pauses_live_incumbent():
    agent = object.__new__(ExactTokenTrajectoryPowerMCMC)
    agent._retained = SimpleNamespace(turns=[])
    agent._retained_checkpoints = [ArtifactCheckpoint('root', '/', 0)]
    agent._retained_index = agent._stage = 0
    agent._block_num = None
    agent._block_size = 3
    agent._mcmc_steps = 2
    agent._decode_ledger = DecodeLedger(0)
    agent._diagnostics = []
    agent._event = lambda *args, **kwargs: None
    agent._retain = lambda *args: None
    agent._require_sampling_budget = lambda _: None
    agent._proposal_budget_sec = lambda: None
    agent._restorable_token_cuts = lambda state: [0, 1, 2]
    agent._draw_exact_cut = lambda *args: (0, 1 / 3)
    agent._environment = object()  # no fork/pause methods: must not be touched

    async def extend(state, *args):
        agent._decode_ledger.charge(3, True)
        completed = SimpleNamespace(terminal=True, sample_id=1,
            response=SimpleNamespace(completion_token_ids=[1, 2, 3]))
        return ExactPolicyState([completed], state.checkpoints)

    agent._extend_incumbent_exact_state = extend
    asyncio.run(agent._search_saved(object(), SimpleNamespace(_model=object()),
                                    'prompt', 'task', object(), []))
    row = agent._diagnostics[-1]
    assert row['proposal_budget_skips'] == 2
    assert row['scored_proposals'] == 0
    assert row['terminal']
    assert row['proposal_generated_tokens'] == 0
    assert row['auxiliary_draws_complete']
    assert not row['mcmc_complete']


@pytest.mark.parametrize('arm', ['uniform', 'scaled', 'credit'])
def test_ablation_config_constructs_agent_without_changing_decode_target(tmp_path, monkeypatch, arm):
    monkeypatch.setenv('OPENAI_API_KEY', 'test-only-no-network')
    config = build_config(arm)
    agent_config = config.agents[0]
    agent = ExactTokenTrajectoryPowerMCMC(logs_dir=tmp_path,
        model_name=agent_config.model_name, **agent_config.kwargs)
    assert agent._fixed_alpha == 2
    assert agent._proposal_temperature == .5
    assert agent._mcmc_steps == 4
    assert agent._exact_scale_global_by_length == (arm != 'uniform')
    assert agent._decode_ledger.proposal_multiplier == (3. if arm == 'credit' else None)
