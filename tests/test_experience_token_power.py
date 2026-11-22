import asyncio
import json
from types import SimpleNamespace

import pytest

from power_agent.compiled_training_experience import (
    CompiledTrainingExperienceContext, InstructionExperienceRetriever,
)
from power_agent.experience_token_power import ExperienceDualLogprobLLM, ExperienceTokenPower
from power_agent.factorial_artifact_mcmc_power import ExactPolicyState, PartialPolicyTurn
from power_agent.incremental_mcmc_power_smc import DualLogprobProposalLLM
from power_agent.power_mh_kernel import log_mh_ratio


def test_instruction_retrieval_ignores_irrelevant_command_vocabulary(tmp_path):
    records = [dict(task_name='parser', instruction='Build a C parser.',
                    search_terms='portfolio finance covariance optimization'),
               dict(task_name='finance', instruction='Solve a financial covariance portfolio allocation problem.',
                    search_terms='gcc cmake parser')]
    path = tmp_path/'index.json'
    path.write_text(json.dumps(dict(scope='terminal_training_trajectories', records=records)))
    r = InstructionExperienceRetriever([path])
    assert r.retrieve('Implement portfolio optimization with covariance estimates.', 1)[0]['task_name'] == 'finance'
    assert all(x['task_name'] != 'finance' for x in r.retrieve(records[1]['instruction']))


def test_frozen_compiled_context_does_not_reload(tmp_path):
    path = tmp_path/'memory.json'
    path.write_text(json.dumps(dict(scope='compiled_terminal_training_experience', records=[dict(
        instruction='Fix build dependencies', guide='When imports fail: inspect the active interpreter.',
        references=[dict(source='training', same_task=False)])])))
    ctx = CompiledTrainingExperienceContext(path)
    path.write_text('{}')
    guide, references = ctx.select('Fix build dependencies')
    assert 'active interpreter' in guide and references[0]['same_task'] is False


@pytest.mark.parametrize('beta,expected,rescores', [(0., [-1.5, -3.], 1),
    (.75, [-.9, -1.8], 1), (1.5, [-.3, -.6], 0)])
def test_same_suffix_scored_in_both_contexts_without_extra_decode(monkeypatch, beta, expected, rescores):
    model = object.__new__(ExperienceDualLogprobLLM)
    model.sglang_dual_logprobs = True
    model.configure_experience('frozen guide', 1.5, beta)
    model._unconditioned_prefix_ids = [7, 8]
    calls = []
    async def generate(self, prefix_ids, max_new_tokens, usage, temperature):
        calls.append(('decode', prefix_ids, temperature))
        return [11, 12], [-.7, -.8], [-.2, -.4], False
    async def score(prefix, suffix, usage):
        calls.append(('score', prefix, suffix))
        return [-1., -2.], []
    monkeypatch.setattr(DualLogprobProposalLLM, '_generate_suffix_at_temperature', generate)
    model._score_under_base = score
    ids, q, p, _ = asyncio.run(model._generate_suffix_at_temperature([3, 4], 2, object(), .8))
    assert ids == [11, 12] and q == [-.7, -.8] and p == [-.2, -.4]
    assert model._last_experience_scores['new_target_logprobs'] == pytest.approx(expected)
    assert len([c for c in calls if c[0] == 'decode']) == 1
    assert len([c for c in calls if c[0] == 'score']) == rescores
    if rescores:
        assert calls[-1] == ('score', [7, 8], [11, 12])


def test_partial_target_scores_survive_both_token_cut_paths():
    turn = SimpleNamespace(input_prompt='p', seed=7, base_logprobs=[-.2, -.4],
        proposal_logprobs=[-.7, -.8], response=SimpleNamespace(completion_token_ids=[11, 12],
        extra=dict(target_logprobs=[-.9, -1.8])))
    a = ExperienceTokenPower._partial_from_turn(turn, 1)
    assert a.target_logprobs == [-.9]
    state = ExactPolicyState([], [object()], PartialPolicyTurn('p', [11,12], [-.2,-.4],
        [-.7,-.8], 7, [-.9,-1.8]))
    prefix = ExperienceTokenPower._prefix_at_token_cut(state, 1)
    assert prefix.partial.target_logprobs == [-.9]


def test_actual_inherited_acceptance_uses_target_difference_and_true_q():
    agent = object.__new__(ExperienceTokenPower)
    agent._fixed_alpha = 1.5
    def state(target, q):
        return ExactPolicyState([], [], PartialPolicyTurn('p', [11], [-100.], [q], 7, [target]))
    old_p, old_q = agent._exact_scores(state(-3., -.7))
    new_p, new_q = agent._exact_scores(state(-1., -.8))
    ratio = log_mh_ratio(1.5, old_p, new_p, old_q, new_q, .3, .6)
    assert ratio == pytest.approx(2.+.1+__import__('math').log(2))


def test_continuation_reuses_target_prefix_without_rescoring_it(monkeypatch):
    model = object.__new__(ExperienceDualLogprobLLM)
    model.configure_experience('guide', 1.5, .75)
    prepared = []
    model._prepare_unconditioned_prefix = lambda prompt, history, prefix: prepared.append(list(prefix))
    async def continuation(self, **kwargs):
        self._last_experience_scores = dict(new_target_logprobs=[-.9], new_memory_logprobs=[-.2],
            new_original_logprobs=[-1.], original_score_requested=True, memory_score_source='T1_rescore')
        return SimpleNamespace(completion_token_ids=[11,12], extra=dict(dual_logprobs={}))
    monkeypatch.setattr(DualLogprobProposalLLM, 'continue_action_response', continuation)
    response = asyncio.run(model.continue_action_response(prompt='p', message_history=[],
        prefix_token_ids=[11], prefix_target_logprobs=[-2.]))
    assert response.extra['target_logprobs'] == [-2., -.9]
    assert prepared == [[11]] and response.extra['experience_scores']['new_token_offset'] == 1


def test_temperature_one_reuses_actual_q_without_same_context_rescore(monkeypatch):
    model = object.__new__(ExperienceDualLogprobLLM)
    model.sglang_dual_logprobs = True
    model.configure_experience('guide', 1.5, 1.5)
    calls = []
    async def generate(self, *args):
        assert self.sglang_dual_logprobs is False
        calls.append('decode')
        return [11,12], [-.7,-.8], None, False
    monkeypatch.setattr(DualLogprobProposalLLM, '_generate_suffix_at_temperature', generate)
    _, q, p, _ = asyncio.run(model._generate_suffix_at_temperature([3,4], 2, object(), 1.))
    assert p == q == [-.7,-.8]
    assert model._last_experience_scores['new_target_logprobs'] == pytest.approx([-1.05,-1.2])
    assert calls == ['decode'] and model.sglang_dual_logprobs is True
