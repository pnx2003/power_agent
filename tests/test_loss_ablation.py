import asyncio
import json
from pathlib import Path

import pytest
from harbor.agents.terminus_2.terminus_2 import Terminus2

from power_agent.budgeted_terminus import BudgetedTerminus2
from power_agent.artifact_mcmc_power import SamplingBudgetExhausted
from scripts.run_loss_ablation import cases, event_metrics, summarize, trial_config


def budgeted_agent():
    agent = object.__new__(BudgetedTerminus2)
    agent._sampling_budget_sec = 0.02
    agent._sampling_boundary_reserve_sec = 0
    return agent


def test_ordinary_agent_stops_on_its_budget_but_does_not_mask_other_timeouts(monkeypatch):
    async def wait(*args, **kwargs):
        await asyncio.sleep(1)

    monkeypatch.setattr(Terminus2, '_run_agent_loop', wait)
    agent = budgeted_agent()
    asyncio.run(agent._run_agent_loop())
    assert agent._stop_reason == 'TimeoutError'

    async def transport_timeout(*args, **kwargs):
        raise TimeoutError('transport')

    monkeypatch.setattr(Terminus2, '_run_agent_loop', transport_timeout)
    with pytest.raises(TimeoutError, match='transport'):
        asyncio.run(agent._run_agent_loop())


def test_ordinary_budget_boundary_prevents_tool_execution(monkeypatch):
    agent = budgeted_agent()
    agent._sampling_deadline = 0

    async def execute(*args, **kwargs):
        pytest.fail('No new action after the budget boundary')

    monkeypatch.setattr(Terminus2, '_execute_commands', execute)
    with pytest.raises(SamplingBudgetExhausted):
        asyncio.run(agent._execute_commands([], None))


def test_config_has_one_attempt_per_case_and_only_busy_flag_differs(tmp_path):
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / 'configs/loss_ablation_v15.json').read_text())
    config['environment'] = json.loads((root / config['environment_template']).read_text())['environment']
    assert len(set(cases(config))) == len(list(cases(config))) == 24
    task = config['tasks'][0]
    a = trial_config(config, tmp_path, task, 'mcmc').agent.kwargs
    b = trial_config(config, tmp_path, task, 'mcmc_busy').agent.kwargs
    assert a.pop('defer_mcmc_while_busy') is False
    assert b.pop('defer_mcmc_while_busy') is True
    assert a == b
    assert a['max_turns'] == 1000000
    assert a['mcmc_steps'] == 2


def test_summary_keeps_pending_unscored_and_uses_only_paired_outcomes(tmp_path):
    config = dict(tasks=['loss'], arms=['mcmc_busy', 'mcmc', 'ordinary_t05', 'ordinary_t1'],
                  historical_losses=[], interpretation=[])
    (tmp_path / 'manifest.json').write_text(json.dumps(config))
    for arm, reward in [('mcmc', 1), ('ordinary_t05', 0)]:
        directory = tmp_path / f'loss--{arm}'
        directory.mkdir()
        (directory / 'result.json').write_text(json.dumps(dict(
            finished_at='2026-09-08T00:00:00', verifier_result={'rewards': {'reward': reward}})))
    report = summarize(tmp_path)
    assert report['arms']['mcmc_busy']['finished'] == 0
    assert report['arms']['mcmc_busy']['scored'] == 0
    assert report['contrasts']['mcmc_plus_adapter']['gains'] == ['loss']
    assert report['contrasts']['busy_scheduling']['paired_tasks'] == 0
    assert report['contrasts']['temperature']['paired_tasks'] == 0


def test_event_audit_recomputes_probability_and_checks_published_ids(tmp_path):
    events = [
        dict(event='root_snapshot', alpha=2),
        dict(event='sample', sample_id=1, base_logprobs=[-1.0],
             proposal_logprobs=[-1.0], completion_token_ids=[1]),
        dict(event='sample', sample_id=2, base_logprobs=[-2.0],
             proposal_logprobs=[-2.0], completion_token_ids=[2]),
        dict(event='checkpoint_loaded', sample_id=0),
        dict(event='prefix_reused', context_sample_ids=[], prefix_commands_reexecuted=0),
        dict(event='proposal', current_sample_ids=[1], proposed_sample_ids=[2], cut_point=0,
             current_cut_points=[0], proposed_cut_points=[0], log_acceptance_ratio=-1,
             accepted=False, log_uniform=-0.5, proposal_wall_seconds=4),
        dict(event='environment_promoted', selected_sample_ids=[1], stop_reason='terminal'),
    ]
    path = tmp_path / 'events.jsonl'
    path.write_text(''.join(json.dumps(e) + '\n' for e in events))
    (tmp_path / 'accepted_state.json').write_text(json.dumps({'selected_sample_ids': [1]}))
    assert event_metrics(path)['audit_issues'] == []
    events[-2]['accepted'] = True
    path.write_text(''.join(json.dumps(e) + '\n' for e in events))
    assert event_metrics(path)['audit_issues'] == ['MH probability/decision mismatch']
