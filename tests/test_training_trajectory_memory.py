import asyncio
import json

import pytest

from power_agent.cost_aware_token_power import CostAwareTokenPower
from power_agent.training_reference_token_power import TrainingReferenceTokenPower
from power_agent.training_trajectory_memory import (
    TrainingTrajectoryContext, experience_segments, task_instruction, transitions,
)
from scripts.run_tb21_training_reference_power import build_config


def bash(command, decision='Inspect the environment'):
    return dict(role='assistant', content=decision, tool_calls=[dict(function=dict(
        name='bash', arguments=dict(command=command)))])


def test_bash_error_action_feedback_and_submission():
    messages = [dict(role='user', content='Please solve this task:\n\nInstall python dependencies'),
                bash('python check.py'), dict(role='tool', content="ModuleNotFoundError: No module named 'numpy'"),
                bash('pip install numpy', 'Install the missing dependency'),
                dict(role='tool', content='Successfully installed numpy (exit_code=0)'),
                bash('echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT')]
    steps, complete = transitions(messages)
    assert complete and len(steps) == 2
    assert steps[1]['kind'] == 'recovery'
    text = '\n'.join(s['text'] for s in experience_segments(steps))
    assert 'ModuleNotFoundError' in text and 'pip install numpy' in text
    assert 'Successfully installed numpy' in text
    assert task_instruction({}, messages) == 'Install python dependencies'


def test_terminus_user_observations_and_completion_claim():
    messages = [dict(role='user', content='Harness\nTask Description:\nFix the package\nCurrent terminal state:\nprompt'),
                dict(role='assistant', content='<think>internal</think>'+json.dumps(dict(
                    analysis='Inspect', plan='Run regression tests', commands=[dict(keystrokes='pytest\n')]))),
                dict(role='user', content='New Terminal Output:\n5 passed'),
                dict(role='assistant', content=json.dumps(dict(analysis='Done', commands=[], task_complete=True)))]
    steps, complete = transitions(messages)
    assert task_instruction({}, messages) == 'Fix the package'
    assert complete and len(steps) == 1
    assert steps[0]['kind'] == 'verification_action' and '5 passed' in steps[0]['feedback_after']


def memory(tmp_path):
    path = tmp_path/'index.json'
    records = [dict(task_name=f'train-{i}', instruction=text, source='tmax-training',
                    quality='author_success_subset_not_locally_reverified', trajectory=dict(file='train.parquet', row=i),
                    segments=[dict(kind='recovery', message_index=5, text='Earlier feedback: missing package\n'
                                   'Decision: install dependency\nAction: pip install numpy\n'
                                   'Observed feedback: installed')])
               for i, text in enumerate(['Fix a python numpy import failure',
                                         'Install scipy python scientific libraries',
                                         'Extract archives with tar'])]
    path.write_text(json.dumps(dict(scope='terminal_training_trajectories', records=records)))
    return path, records


def test_training_retrieval_is_bounded_frozen_and_excludes_identical_task(tmp_path):
    path, records = memory(tmp_path)
    ctx = TrainingTrajectoryContext(path, max_chars=1024)
    path.write_text('{}')
    guide, selected = ctx.select(records[0]['instruction'])
    assert guide and len(guide) <= 1024
    assert all(x['task_name'] != 'train-0' and not x['same_task'] for x in selected)
    assert 'pip install numpy' in guide and 'Observed feedback' in guide


def test_evaluation_reference_index_is_rejected(tmp_path):
    path = tmp_path/'eval.json'; path.write_text(json.dumps(dict(records=[])))
    with pytest.raises(ValueError, match='training rollouts'):
        TrainingTrajectoryContext(path)


def test_training_agent_freezes_context_into_original_mh_prompt(tmp_path, monkeypatch):
    path, _ = memory(tmp_path)
    monkeypatch.setenv('OPENAI_API_KEY', 'test-only-no-network')
    config = build_config(reference_index=str(path)); spec = config.agents[0]
    agent = TrainingReferenceTokenPower(logs_dir=tmp_path, model_name=spec.model_name, **spec.kwargs)
    calls, events = [], []
    async def loop(self, prompt, chat, original_instruction):
        calls.append((prompt, original_instruction))
    monkeypatch.setattr(CostAwareTokenPower, '_run_agent_loop', loop)
    agent._event = lambda name, **kwargs: events.append((name, kwargs))
    asyncio.run(agent._run_agent_loop('Current prompt', object(), 'Resolve a python scipy dependency error'))
    assert 'pip install numpy' in calls[0][0]
    assert calls[0][1] == 'Resolve a python scipy dependency error'
    assert agent._fixed_alpha == 2 and agent._transition_cache_size == 0
    assert not agent._final_candidate_selection
    assert events[0][1]['same_context_for_p_and_q'] and not events[0][1]['updated_inside_chain']
    control = build_config(use_memory=False)
    assert control.agents[0].kwargs['mcmc_steps'] == spec.kwargs['mcmc_steps'] == 2
    assert 'reference_index_path' not in control.agents[0].kwargs
