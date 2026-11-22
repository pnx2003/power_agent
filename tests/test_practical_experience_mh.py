import asyncio
import math
from pathlib import Path
import random
from types import SimpleNamespace

import pytest

from power_agent.artifact_mcmc_power import ArtifactCheckpoint
from power_agent.diagnostic_experience_power import DiagnosticExperiencePower, ReturnedTokenBudget
from power_agent.factorial_artifact_mcmc_power import ExactPolicyState, PartialPolicyTurn
from power_agent.power_mh_kernel import log_mh_ratio
from power_agent.practical_experience_mh import PracticalExperienceMH
from power_agent.sampling_cost import DecodeLedger
from scripts.run_tb21_v82_experience_mh import ARMS, build_config


def state(n, q=-1., target=-1.5):
    return ExactPolicyState([], [ArtifactCheckpoint('image', '/app', 0)],
        PartialPolicyTurn('prompt', list(range(n)), [q]*n, [q]*n, 0, [target]*n))


@pytest.mark.parametrize('arm', ARMS)
def test_actual_configs_enable_mh_and_keep_shared_total_caps(monkeypatch, tmp_path, arm):
    monkeypatch.setenv('OPENAI_API_KEY', 'offline-test')
    memory = Path('/cpfs01/pnx/power_agent/artifacts/v80_efficiency_source_20261008/compiled_training_experience.json')
    config = build_config(arm, memory, 145)
    spec = config.agents[0]
    agent = PracticalExperienceMH(logs_dir=tmp_path, model_name=spec.model_name, **spec.kwargs)
    assert agent._mcmc_steps == (0 if arm == 'guide' else 1)
    assert agent._experience_beta == {'guide':1., 'mixed_mh':.5, 'memory_mh':1.5}[arm]
    assert agent._llm.target_alpha == agent._fixed_alpha
    assert agent.public_review_limit == 0
    assert agent.returned_budget.limit == 65536
    assert spec.override_timeout_sec == 7200
    assert agent._decode_ledger.proposal_token_limit == 12288
    assert agent._decode_ledger.proposal_multiplier == .5
    assert agent._proposal_timeout_sec == 180
    assert agent._mh_rewind_tokens == 2048
    assert agent._sampling_target() == {'guide': 'single_frozen_memory_policy',
        'mixed_mh': 'p_original^1.0 * p_frozen_training_memory^0.5',
        'memory_mh': 'p_frozen_training_memory^1.5'}[arm]


@pytest.mark.parametrize('mode,beta', [('memory_mh', 1.5), ('mixed_mh', .5)])
def test_real_target_scores_and_acceptance_preserve_two_state_probability_flow(mode, beta):
    agent = object.__new__(PracticalExperienceMH)
    agent._fixed_alpha = 1.5
    p0, pm = [.8, .2], [.3, .7]
    scores = [agent._exact_scores(state(1, math.log(pm[i]),
              (1.5-beta)*math.log(p0[i])+beta*math.log(pm[i]))) for i in range(2)]
    mass = [math.exp(1.5*p) for p, _ in scores]
    pi = [m/sum(mass) for m in mass]
    def transition(i, j):
        return pm[j]*math.exp(min(0., log_mh_ratio(1.5, scores[i][0], scores[j][0],
                                                scores[i][1], scores[j][1], 1., 1.)))
    assert pi[0]*transition(0, 1) == pytest.approx(pi[1]*transition(1, 0), abs=1e-14)
    if mode == 'memory_mh':
        assert pi[1] > .7


def test_forward_and_reverse_cuts_are_normalized_over_each_states_local_support():
    agent = object.__new__(PracticalExperienceMH)
    agent._mh_rewind_tokens = 3
    agent._cost_cut_parameters = (3, 4, 8, 8)
    old, new = state(10), state(9)
    a, b = agent._restorable_token_cuts(old), agent._restorable_token_cuts(new)
    assert a == [7, 8, 9] and b == [6, 7, 8]
    assert sum(agent._state_cut_probability(old, c, a) for c in a) == pytest.approx(1.)
    assert sum(agent._state_cut_probability(new, c, b) for c in b) == pytest.approx(1.)
    assert agent._state_cut_probability(new, 9, b) == 0.
    assert agent._state_cut_probability(new, 7, b) > 0.


def test_actual_search_retries_timeout_then_scores_and_accepts_mh(monkeypatch):
    agent = object.__new__(PracticalExperienceMH)
    agent._mh_rewind_tokens = 2
    agent._mh_timeout_retries = 2
    agent._mh_timeouts = 0
    agent._meaningful_action_limit = 128
    agent._mh_finishing_reserve_tokens = 8
    agent._mcmc_steps = 1
    agent._fixed_alpha = 1.5
    agent._stage = 0
    agent._block_num = 3
    agent._block_size = 4
    agent._retained = SimpleNamespace(turns=[])
    agent._retained_checkpoints = state(0).checkpoints
    agent._retained_index = 0
    agent._exact_stop_search_on_terminal = True
    agent._exact_continue_after_proposal_timeout = True
    agent._search_disabled_reason = None
    agent._sampling_deadline = None
    agent._proposal_spent_sec = 0.
    agent._decode_ledger = DecodeLedger(.5, proposal_token_limit=20)
    agent.returned_budget = ReturnedTokenBudget(100)
    agent._rng = random.Random(7)
    agent._diagnostics = []
    agent._aux_responses = []
    agent._cost_cut_parameters = (2, 4, 8, 8)
    agent._seed = lambda *args: 1
    agent._proposal_allowance_sec = lambda: 1.
    agent._proposal_budget_sec = lambda: None
    agent._context_for_state = lambda chat, prompt, turns: (chat, prompt, False)
    events, pauses = [], []
    agent._event = lambda name, **kw: events.append((name, kw))
    monkeypatch.setattr(DiagnosticExperiencePower, '_require_sampling_budget', lambda *args: None)
    async def pause(container):
        pauses.append(('pause', container))
    async def unpause(container):
        pauses.append(('unpause', container))
    agent._environment = SimpleNamespace(_pause_branch_parent=pause, _unpause_branch_parent=unpause)
    async def incumbent(previous, target, *args):
        agent._decode_ledger.charge(4, True)
        if agent._stage < 3:
            return state(target)
        response = SimpleNamespace(completion_token_ids=list(range(target)), extra={'target_logprobs': [-1.5]*target})
        turn = SimpleNamespace(terminal=True, response=response, proposal_logprobs=[-1.]*target, sample_id=1)
        return ExactPolicyState([turn], state(0).checkpoints*2)
    agent._extend_incumbent_exact_state = incumbent
    async def fork(*args):
        return SimpleNamespace(environment=object())
    agent._fork_checkpoint = fork
    async def proposal(prefix, target, *args):
        if agent._stage == 1:
            raise TimeoutError('transient fork timeout')
        agent._decode_ledger.charge(target-agent._exact_token_count(prefix), False)
        return state(target)
    agent._extend_exact_state = proposal
    async def collect(*args):
        pass
    agent._collect_checkpoints = collect
    agent._retain = lambda turns, checkpoints, index: setattr(agent, '_retained', SimpleNamespace(turns=turns))
    root_chat = SimpleNamespace(_model=SimpleNamespace(tokenizer=SimpleNamespace(decode=lambda *args, **kw:'partial')))
    asyncio.run(agent._search_saved(SimpleNamespace(branch_containers=['live','proposal']), root_chat,
                                   'prompt', 'host', object(), []))
    failed = [e for name,e in events if name == 'exact_token_proposal_failed']
    scored = [e for name,e in events if name == 'exact_token_proposal']
    assert failed[0]['outcome'] == 'timeout_self_transition_retry_next_stage'
    assert len(scored) == 1 and scored[0]['accepted']
    assert agent._search_disabled_reason is None
    assert ('unpause', 'live') in pauses
    assert agent._retained.turns[-1].terminal


def test_timeout_retries_are_bounded_and_then_keep_the_live_actor():
    agent = object.__new__(PracticalExperienceMH)
    agent._mh_timeout_retries, agent._mh_timeouts = 2, 0
    agent._search_disabled_reason = None
    events = []
    agent._event = lambda name, **kw: events.append(kw)
    for _ in range(3):
        agent._record_exact_proposal_timeout(TimeoutError(), 0, 1, 180.)
    assert agent._search_disabled_reason == 'proposal_timeout_continue_incumbent'
    assert [e['outcome'] for e in events] == ['timeout_self_transition_retry_next_stage']*2+['search_disabled_continue_live_incumbent']


def test_mh_stops_at_finishing_reserve_but_live_waiting_can_continue(monkeypatch):
    agent = object.__new__(PracticalExperienceMH)
    agent._mcmc_steps = 1
    agent._search_disabled_reason = None
    agent._mh_finishing_reserve_tokens = 20
    agent._meaningful_action_limit = 2
    agent.returned_budget = ReturnedTokenBudget(100)
    agent.returned_budget.charge(85)
    agent._retained = SimpleNamespace(turns=[SimpleNamespace(commands=[SimpleNamespace(keystrokes='make')])]+
        [SimpleNamespace(commands=[SimpleNamespace(keystrokes='')]) for _ in range(80)])
    agent._event = lambda *args, **kw: None
    monkeypatch.setattr(DiagnosticExperiencePower, '_require_sampling_budget', lambda *args: None)
    agent._require_sampling_budget('before_generation')
    assert agent._search_disabled_reason == 'finishing_decode_reserve'
    assert agent.returned_budget.limit-agent.returned_budget.used == 15
