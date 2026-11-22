import asyncio
from types import SimpleNamespace

import pytest

from power_agent.diagnostic_experience_power import DiagnosticExperiencePower, ReturnedTokenBudget, TotalDecodeExhausted
from power_agent.practical_experience_agent import PracticalExperienceAgent, action_counts
from power_agent.rotating_mirror_environment import RotatingMirrorAgentBayEnvironment
from pnx.agentbay_env import AgentBayEnvironment
from scripts.run_tb21_v81_practical import ARMS, TASKS_BY_HOST, build_config
from scripts import run_tb21_v81_practical as pilot
from pathlib import Path


def turn(sample, keys, pending=False):
    return SimpleNamespace(sample_id=sample, commands=[SimpleNamespace(keystrokes=k) for k in keys],
                           pending_completion_after=pending, terminal_output='Python.h missing headers')


def agent(monkeypatch):
    a = object.__new__(PracticalExperienceAgent)
    a.returned_budget = ReturnedTokenBudget(100)
    a._meaningful_action_limit = 2
    a._finish_warning_tokens = 20
    a._adaptive_experience = True
    a._turn_prompt_key = a._turn_prompt_text = None
    a._event = lambda *args, **kwargs: None
    monkeypatch.setattr(DiagnosticExperiencePower, '_require_sampling_budget', lambda *args: None)
    return a


def test_waiting_does_not_exhaust_action_limit(monkeypatch):
    a = agent(monkeypatch)
    turns = [turn(1, ['make\n'])]+[turn(i, ['']) for i in range(2, 100)]
    a._retained = SimpleNamespace(turns=turns)
    assert action_counts(turns) == (1, 98)
    a._require_sampling_budget('before_generation')
    turns.append(turn(100, ['install\n']))
    with pytest.raises(TotalDecodeExhausted, match='meaningful_action_limit'):
        a._require_sampling_budget('before_generation')


def test_completion_confirmation_remains_possible_after_last_action(monkeypatch):
    a = agent(monkeypatch)
    a._retained = SimpleNamespace(turns=[turn(1, ['make']), turn(2, ['check'], pending=True)])
    a._require_sampling_budget('before_confirmation')


def test_budget_warning_and_lessons_remain_frozen_during_partial_continuation(monkeypatch):
    a = agent(monkeypatch)
    monkeypatch.setattr(DiagnosticExperiencePower, '_with_live_experience',
                        lambda self, prompt, turns, **kw: prompt+' CONDITIONAL LESSON')
    turns = [turn(1, ['make'])]
    first = a._with_live_experience('PUBLIC STATE', turns, log_event=True)
    a.returned_budget.charge(85)
    assert a._with_live_experience('PUBLIC STATE', turns, log_event=True) == first
    second = a._with_live_experience('NEXT STATE', turns+[turn(2, ['check'])], log_event=True)
    assert 'Budget is now limited' in second
    assert '15 tokens' in second
    assert a.returned_budget.limit == 100


def test_repaired_plain_control_does_not_inject_lessons(monkeypatch):
    a = agent(monkeypatch)
    a._adaptive_experience = False
    monkeypatch.setattr(DiagnosticExperiencePower, '_with_live_experience',
                        lambda *args, **kw: pytest.fail('Plain control must not retrieve experience'))
    text = a._with_live_experience('PUBLIC STATE', [turn(1, ['make'])], log_event=True)
    assert 'Remaining total output budget' in text


@pytest.mark.parametrize('arm', ARMS)
def test_pilot_controls_share_real_limits_and_only_change_lesson_injection(tmp_path, monkeypatch, arm):
    monkeypatch.setenv('OPENAI_API_KEY', 'offline-test')
    memory = Path('/cpfs01/pnx/power_agent/artifacts/v80_efficiency_source_20261008/compiled_training_experience.json')
    config = build_config(arm, memory, 145)
    spec = config.agents[0]
    a = PracticalExperienceAgent(logs_dir=tmp_path, model_name=spec.model_name, **spec.kwargs)
    assert config.n_concurrent_trials == spec.n_concurrent == 1
    assert config.datasets[0].task_names == TASKS_BY_HOST[145]
    assert a._adaptive_experience == (arm == 'adaptive')
    assert a._mcmc_steps == 0
    assert a._meaningful_action_limit == 128
    assert a.returned_budget.limit == 65536
    assert spec.override_timeout_sec == 7200
    assert a.public_review_limit == 1 and a.public_review_max_tokens == 2048
    assert spec.kwargs['llm_kwargs']['max_tokens'] == 8192
    assert a._fixed_alpha == a._experience_beta == 1
    assert config.environment.kwargs['registry_mirrors'] == ['https://docker.1panel.live', 'https://docker.m.daocloud.io']
    assert 'registry_mirror' not in config.environment.kwargs


def test_public_reviewer_keeps_original_task_without_execution_protocol(monkeypatch):
    a = agent(monkeypatch)
    seen = []
    async def run_loop(self, initial, chat, original):
        seen.append((initial, original))
    monkeypatch.setattr(DiagnosticExperiencePower, '_run_agent_loop', run_loop)
    asyncio.run(a._run_agent_loop('Original requirement', None))
    assert seen[0][1] == 'Original requirement'
    assert 'Execution budget protocol' in seen[0][0]


def test_progress_comparison_pairs_tasks_and_excludes_unmatched_results(tmp_path, monkeypatch):
    fixtures = {}
    cells = []
    for arm, outcomes in [('plain', [('beta', 0), ('alpha', 1), ('gamma', 1)]),
                          ('adaptive', [('alpha', 1), ('delta', 0), ('beta', 1)])]:
        job = tmp_path/arm
        for name, reward in outcomes:
            path = job/name/'result.json'
            path.parent.mkdir(parents=True)
            path.touch()
            fixtures[str(path)] = dict(task=name, reward=reward, exception=None,
                n_output_tokens=10, n_input_tokens=100, agent_execution=None, finished_at='', result=str(path))
        cells.append(dict(arm=arm, host=145, seed=1, job=str(job), status='running', pid=None))
    monkeypatch.setattr(pilot, 'result_metadata', lambda p: dict(fixtures[str(p)]))
    monkeypatch.setattr(pilot, 'RESULTS', tmp_path/'progress.json')
    pilot.status(dict(cells=cells, total_trials=6, status='running', evaluation='test'))
    import json
    report = json.loads((tmp_path/'progress.json').read_text())
    assert report['matched_scored_tasks'] == ['alpha', 'beta']
    assert report['matched']['gained'] == 1 and report['matched']['lost'] == 0
    assert report['matched']['left']['attempts'] == report['matched']['right']['attempts'] == 2
    assert report['all_attempt_costs']['attempts'] == 6


def test_image_retries_rotate_mirrors_without_falling_back_to_blocked_hub(monkeypatch):
    env = object.__new__(RotatingMirrorAgentBayEnvironment)
    env._registry_mirror = ['https://primary', 'https://secondary']
    env.logger = SimpleNamespace(info=lambda *args: None)
    seen = []
    async def ensure():
        pass
    async def pull(self, image, attempt, seconds):
        seen.append((image, attempt, self._registry_mirror))
    env._ensure_docker = ensure
    monkeypatch.setattr(AgentBayEnvironment, '_pull_image_once', pull)
    async def run():
        for i in (1, 2, 3):
            await env._pull_image_once('original/image:tag', i, 100)
    asyncio.run(run())
    assert seen == [('original/image:tag', 1, 'https://primary'),
                    ('original/image:tag', 2, 'https://secondary'),
                    ('original/image:tag', 3, 'https://primary')]
