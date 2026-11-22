import asyncio
from types import SimpleNamespace

import pytest
from harbor.llms.chat import Chat

from power_agent.artifact_mcmc_power import ArtifactCheckpoint
from power_agent.power_review import ReviewResponseError, review_candidate, review_evidence, validate_review
from power_agent.reviewed_artifact_mcmc_power import ReviewedArtifactMCMCPower
from tests.test_artifact_mcmc_power import make_agent
from tests.test_cumulative_mcmc_power import turn


def make_reviewed(tmp_path, monkeypatch):
    agent, env, executed, loaded, events = make_agent(tmp_path, monkeypatch)
    agent.__class__ = ReviewedArtifactMCMCPower
    for key, value in dict(_review_timeout_sec=5, _review_candidate_limit=3,
            _completion_repair_rounds=2, _completion_repair_turns=4,
            _completion_repair_budget_sec=60, _review_sessions={}, _review_feedback={},
            _review_calls=0, _post_search_review=False, _sampling_budget_sec=600,
            _sampling_boundary_reserve_sec=120, _final_candidate_selection=True,
            _completed_candidate_limit=8, _task_instruction='task',
            _max_episodes=2, _mcmc_steps=0).items():
        setattr(agent, key, value)
    propose = agent._propose_next_turn

    async def finish(chat, prompt, seed):
        item = await propose(chat, prompt, seed)
        item.complete = item.sample_id >= 2
        item.terminal = item.sample_id in {2, 4, 6}
        return item

    agent._propose_next_turn = finish
    return agent, env, executed, loaded, events


def test_numerical_failure_overrides_a_false_complete_claim():
    evidence = dict(action_ledger=[], detailed_steps=[{'output': 'Measured 1.15; PASS'}])
    review = dict(status='complete', findings=[], numeric_checks=[dict(
        requirement_quote='speedup >= 1.2', observed_text='1.15', operator='>=', limit_text='1.2')])
    result = validate_review(review, 'Need speedup >= 1.2.', evidence)
    assert result['status'] == 'needs_work'
    assert result['numeric_checks'][0]['passes'] is False


def test_variable_numeric_requirement_needs_repeated_grounded_measurements():
    evidence = dict(action_ledger=[], detailed_steps=[{'output': 'speedup 1.25'}])
    review = dict(status='complete', findings=[], numeric_checks=[dict(
        requirement_quote='speedup >= 1.2', observed_text='1.25', operator='>=',
        limit_text='1.2')])
    contract = {'requirements': [dict(requirement_quote='speedup >= 1.2',
                                      evidence_policy='repeated_measurement')]}
    result = validate_review(review, 'Need speedup >= 1.2.', evidence, contract)
    assert result['status'] == 'uncertain'
    assert result['numeric_checks'][0]['passes'] is True
    assert result['numeric_checks'][0]['evidence_sufficient'] is False


def test_repeated_numeric_requirement_fails_if_any_measurement_fails():
    evidence = dict(action_ledger=[], detailed_steps=[{'output': 'speedups 1.25 and 1.18'}])
    review = dict(status='complete', findings=[], numeric_checks=[dict(
        requirement_quote='speedup >= 1.2', observed_text='1.25',
        observed_texts=['1.25', '1.18'], operator='>=', limit_text='1.2')])
    contract = {'requirements': [dict(requirement_quote='speedup >= 1.2',
                                      evidence_policy='repeated_measurement')]}
    result = validate_review(review, 'Need speedup >= 1.2.', evidence, contract)
    assert result['status'] == 'needs_work'
    assert result['numeric_checks'][0]['evidence_sufficient'] is True


def test_reviewer_cannot_invent_an_unstated_threshold():
    review = dict(status='needs_work', findings=[], numeric_checks=[dict(
        requirement_quote='speedup >= 1.3', observed_text='1.15', operator='>=', limit_text='1.3')])
    result = validate_review(review, 'Need speedup >= 1.2.',
                             dict(action_ledger=[], detailed_steps=[{'output': 'Measured 1.15'}]))
    assert result['numeric_checks'][0]['grounded'] is False
    assert 'passes' not in result['numeric_checks'][0]


def test_paraphrased_requirement_does_not_discard_useful_review():
    review = dict(status='needs_work', findings=[dict(requirement_quote='speedup must reach 1.2',
                  evidence='Both branches print PASS.', next_action='Fix the validation code.')], numeric_checks=[])
    result = validate_review(review, 'Need speedup >= 1.2.', dict(action_ledger=[], detailed_steps=[]))
    assert result['status'] == 'needs_work'
    assert result['findings'][0]['requirement_quote_verified'] is False


def test_evidence_keeps_last_real_action_after_many_completion_messages():
    turns = [turn(i) for i in range(1, 31)]
    for item in turns[3:]:
        item.commands = []
    evidence = review_evidence('one', turns)
    assert 3 in {row['step'] for row in evidence['detailed_steps']}
    assert len(evidence['action_ledger']) == 30


def test_single_candidate_is_reviewed_and_repaired_without_mh_or_replay(tmp_path, monkeypatch):
    agent, env, executed, loaded, events = make_reviewed(tmp_path, monkeypatch)
    reviewed = []

    async def review(model, task, candidate, contract=None, **kwargs):
        reviewed.append(candidate['candidate_id'])
        status = 'needs_work' if len(reviewed) == 1 else 'complete'
        return dict(status=status, findings=[], numeric_checks=[], reason='Check the actual output.'), {
            'prompt_tokens': 5, 'completion_tokens': 2}

    async def rank(model, task, reviews, **kwargs):
        return {'ranking': ['repaired-1', 'incumbent'], 'reason': 'The new evidence resolves the issue.'}, {}

    async def confirm(*args, **kwargs):
        return {
            'recommended_candidate': 'repaired-1',
            'recommended_status': 'complete',
            'confidence': 'high',
            'contract_checks': [],
            'findings': [],
            'reason': 'Raw evidence supports the repaired candidate.',
        }, {}

    monkeypatch.setattr('power_agent.reviewed_artifact_mcmc_power.review_candidate', review)
    monkeypatch.setattr('power_agent.reviewed_artifact_mcmc_power.rank_candidates', rank)
    monkeypatch.setattr('power_agent.reviewed_artifact_mcmc_power.check_ranking', confirm)
    chat = Chat(SimpleNamespace(model_name='test'))
    state = asyncio.run(agent._sample_cumulative('root', chat))
    assert reviewed == ['incumbent', 'repaired-1']
    assert env.selected == [t.sample_id for t in state.turns] == [1, 2, 3, 4]
    assert executed == [1, 2, 3, 4] and loaded == [2]
    assert 'ORIGINAL TASK:\ntask' in state.turns[2].input_prompt
    assert not any(e['event'] == 'proposal' for e in events)
    assert agent._last_review['status'] == 'complete'
    assert chat.total_output_tokens == 12
    rebuilt, _, _ = agent._context_for_state(Chat(SimpleNamespace(model_name='test')), 'root', state.turns)
    assert any('Independent review after trajectory search' in str(m) for m in rebuilt.messages)


def test_second_consecutive_failed_review_branches_to_a_new_strategy(tmp_path, monkeypatch):
    agent, env, _, loaded, events = make_reviewed(tmp_path, monkeypatch)

    async def review(*args, **kwargs):
        return dict(status='needs_work', findings=[dict(
            requirement_quote='task', evidence='Still unresolved.',
            next_action='Try another implementation.')], numeric_checks=[],
            reason='The requirement remains unresolved.'), {}

    async def rank(model, task, reviews, **kwargs):
        newest = next(candidate for candidate in reviews if candidate != list(reviews)[0])
        return {'ranking': [newest, list(reviews)[0]], 'reason': 'Try the new result.'}, {}

    async def confirm(model, task, contract, candidates, reviews, decision, **kwargs):
        selected = decision['ranking'][0]
        return {
            'recommended_candidate': selected,
            'recommended_status': 'needs_work',
            'confidence': 'high',
            'contract_checks': [],
            'findings': [dict(requirement_quote='task', evidence='Still unresolved.',
                              next_action='Try another implementation.')],
            'reason': 'The newer branch is preferable but unresolved.',
        }, {}

    monkeypatch.setattr('power_agent.reviewed_artifact_mcmc_power.review_candidate', review)
    monkeypatch.setattr('power_agent.reviewed_artifact_mcmc_power.rank_candidates', rank)
    monkeypatch.setattr('power_agent.reviewed_artifact_mcmc_power.check_ranking', confirm)
    state = asyncio.run(agent._sample_cumulative('root', Chat(SimpleNamespace(model_name='test'))))
    alternative = next(event for event in events
                       if event['event'] == 'alternative_strategy_started')
    assert alternative['cut_point'] == 0
    assert loaded[-1] == 0
    assert any('ALTERNATIVE-STRATEGY REQUIREMENT' in turn.input_prompt
               for turn in state.turns)


def test_contradictory_ranking_keeps_incumbent(tmp_path, monkeypatch):
    agent, _, _, _, events = make_reviewed(tmp_path, monkeypatch)
    agent._sampling_deadline = __import__('time').monotonic() + 30

    async def rank(*args, **kwargs):
        return {'ranking': ['bad', 'incumbent'], 'reason': 'incumbent is more reliable'}, {}

    async def confirm(*args, **kwargs):
        return {'consistent': False, 'reason': 'The explanation recommends the other candidate.'}, {}

    monkeypatch.setattr('power_agent.reviewed_artifact_mcmc_power.rank_candidates', rank)
    monkeypatch.setattr('power_agent.reviewed_artifact_mcmc_power.check_ranking', confirm)
    options = [{'candidate_id': 'incumbent'}, {'candidate_id': 'bad'}]
    selected, _ = asyncio.run(agent._choose(options, {}, SimpleNamespace(model_name='test'), 'task', []))
    assert selected == options[0]
    assert any(e['event'] == 'candidate_ranking_failed' for e in events)


def test_independent_audit_receives_raw_actions_and_can_override_ranking(tmp_path, monkeypatch):
    agent, _, _, _, events = make_reviewed(tmp_path, monkeypatch)
    agent._sampling_deadline = __import__('time').monotonic() + 30
    incumbent = {'candidate_id': 'incumbent', 'turns': [turn(1)]}
    alternative = {'candidate_id': 'candidate', 'turns': [turn(2)]}
    reviews = {
        'incumbent': dict(status='complete', findings=[], numeric_checks=[], reason='first pass'),
        'candidate': dict(status='complete', findings=[], numeric_checks=[], reason='first pass'),
    }

    async def rank(*args, **kwargs):
        return {'ranking': ['incumbent', 'candidate'], 'reason': 'Earlier ranking.'}, {}

    async def audit(model, task, contract, candidates, supplied_reviews, decision, **kwargs):
        assert contract is None
        assert candidates['incumbent']['detailed_steps'][0]['commands']
        assert candidates['candidate']['detailed_steps'][0]['output'] == 'output-2'
        assert supplied_reviews == reviews
        assert decision['ranking'][0] == 'incumbent'
        return {
            'recommended_candidate': 'candidate',
            'recommended_status': 'complete',
            'confidence': 'high',
            'contract_checks': [],
            'findings': [],
            'reason': 'Raw evidence favors candidate.',
        }, {}

    monkeypatch.setattr('power_agent.reviewed_artifact_mcmc_power.rank_candidates', rank)
    monkeypatch.setattr('power_agent.reviewed_artifact_mcmc_power.check_ranking', audit)
    selected, _ = asyncio.run(agent._choose(
        [incumbent, alternative], reviews, SimpleNamespace(model_name='test'), 'task', []))
    assert selected is alternative
    assert next(e for e in events if e['event'] == 'candidate_ranking')['confirmation'][
        'recommended_candidate'] == 'candidate'


def test_low_confidence_audit_cannot_replace_incumbent(tmp_path, monkeypatch):
    agent, _, _, _, _ = make_reviewed(tmp_path, monkeypatch)
    agent._sampling_deadline = __import__('time').monotonic() + 30
    options = [{'candidate_id': 'incumbent', 'turns': [turn(1)]},
               {'candidate_id': 'candidate', 'turns': [turn(2)]}]
    reviews = {item['candidate_id']: dict(
        status='complete', findings=[], numeric_checks=[], reason='first pass') for item in options}

    async def rank(*args, **kwargs):
        return {'ranking': ['candidate', 'incumbent'], 'reason': 'Weak preference.'}, {}

    async def audit(*args, **kwargs):
        return {
            'recommended_candidate': 'candidate',
            'recommended_status': 'complete',
            'confidence': 'medium',
            'contract_checks': [],
            'findings': [],
            'reason': 'Difference is not established.',
        }, {}

    monkeypatch.setattr('power_agent.reviewed_artifact_mcmc_power.rank_candidates', rank)
    monkeypatch.setattr('power_agent.reviewed_artifact_mcmc_power.check_ranking', audit)
    selected, _ = asyncio.run(agent._choose(
        options, reviews, SimpleNamespace(model_name='test'), 'task', []))
    assert selected is options[0]


def test_grounded_audit_failure_is_merged_into_selected_review(tmp_path, monkeypatch):
    agent, _, _, _, _ = make_reviewed(tmp_path, monkeypatch)
    agent._sampling_deadline = __import__('time').monotonic() + 30
    options = [{'candidate_id': 'incumbent', 'turns': [turn(1)]},
               {'candidate_id': 'candidate', 'turns': [turn(2)]}]
    reviews = {item['candidate_id']: dict(
        status='complete', findings=[], numeric_checks=[], reason='first pass') for item in options}

    async def rank(*args, **kwargs):
        return {'ranking': ['candidate', 'incumbent'], 'reason': 'Initial preference.'}, {}

    async def audit(*args, **kwargs):
        return {
            'recommended_candidate': 'candidate',
            'recommended_status': 'needs_work',
            'confidence': 'high',
            'contract_checks': [],
            'findings': [{
                'requirement_quote': 'must preserve ordering',
                'evidence': 'The commands reverse it.',
                'next_action': 'Correct and verify the ordering.',
            }],
            'reason': 'The selected artifact violates an explicit convention.',
        }, {}

    monkeypatch.setattr('power_agent.reviewed_artifact_mcmc_power.rank_candidates', rank)
    monkeypatch.setattr('power_agent.reviewed_artifact_mcmc_power.check_ranking', audit)
    selected, _ = asyncio.run(agent._choose(options, reviews, SimpleNamespace(model_name='test'),
                                             'Output must preserve ordering.', []))
    merged = agent._merge_selection_audit(reviews['candidate'], selected)
    assert selected is options[1]
    assert merged['status'] == 'needs_work'
    assert merged['findings'][0]['requirement_quote_verified']


def test_focused_semantic_check_can_reject_a_complete_audit(tmp_path, monkeypatch):
    agent, _, _, _, events = make_reviewed(tmp_path, monkeypatch)
    agent._sampling_deadline = __import__('time').monotonic() + 30
    requirement = {
        'requirement_quote': 'must preserve ordering',
        'normalized_rule': 'Every emitted pair preserves ordering.',
        'evidence_needed': 'Inspect every pair.',
        'verification_kind': 'semantic_mapping',
    }
    agent._task_contract = {'requirements': [requirement], 'ambiguities': []}
    options = [{'candidate_id': 'incumbent', 'turns': [turn(1)]},
               {'candidate_id': 'candidate', 'turns': [turn(2)]}]
    reviews = {item['candidate_id']: dict(
        status='complete', findings=[], numeric_checks=[], reason='first pass') for item in options}

    async def rank(*args, **kwargs):
        return {'ranking': ['candidate', 'incumbent'], 'reason': 'Initial preference.'}, {}

    async def audit(*args, **kwargs):
        return {
            'recommended_candidate': 'candidate',
            'recommended_status': 'complete',
            'confidence': 'high',
            'contract_checks': [{
                'requirement_quote': requirement['requirement_quote'],
                'candidate_id': 'candidate',
                'observed_semantics': 'claimed pass',
                'passes': True,
            }],
            'findings': [],
            'reason': 'Initial audit passed.',
        }, {}

    async def focused(*args, **kwargs):
        return {
            'literal_objects': ['output-2'],
            'derived_objects': ['The emitted pair is reversed.'],
            'passes': False,
            'violation': 'A literal pair violates the required ordering.',
            'reason': 'Counterexample found.',
        }, {}

    monkeypatch.setattr('power_agent.reviewed_artifact_mcmc_power.rank_candidates', rank)
    monkeypatch.setattr('power_agent.reviewed_artifact_mcmc_power.check_ranking', audit)
    monkeypatch.setattr('power_agent.reviewed_artifact_mcmc_power.verify_contract_requirement',
                        focused)
    selected, _ = asyncio.run(agent._choose(options, reviews, SimpleNamespace(model_name='test'),
                                             'Output must preserve ordering.', []))
    merged = agent._merge_selection_audit(reviews['candidate'], selected)
    assert merged['status'] == 'needs_work'
    assert any(event['event'] == 'contract_requirement_checked' for event in events)


def test_failed_repair_can_restore_prior_files_and_matching_context(tmp_path, monkeypatch):
    agent, env, executed, loaded, _ = make_reviewed(tmp_path, monkeypatch)
    agent._completion_repair_rounds = 1

    async def review(*args, **kwargs):
        return dict(status='needs_work', findings=[], numeric_checks=[], reason='unresolved'), {}

    async def rank(*args, **kwargs):
        return dict(ranking=['incumbent', 'repaired-1'], reason='Previous version is better.'), {}

    async def confirm(*args, **kwargs):
        return dict(consistent=True, reason='agrees'), {}

    monkeypatch.setattr('power_agent.reviewed_artifact_mcmc_power.review_candidate', review)
    monkeypatch.setattr('power_agent.reviewed_artifact_mcmc_power.rank_candidates', rank)
    monkeypatch.setattr('power_agent.reviewed_artifact_mcmc_power.check_ranking', confirm)
    state = asyncio.run(agent._sample_cumulative('root', Chat(SimpleNamespace(model_name='test'))))
    assert executed == [1, 2, 3, 4]
    assert loaded == [2, 2]
    assert env.selected == [t.sample_id for t in state.turns] == [1, 2]


def test_publication_does_not_stop_at_a_completion_reopened_by_review(tmp_path, monkeypatch):
    agent, _, _, _, _ = make_reviewed(tmp_path, monkeypatch)
    old, repaired = turn(1, complete=True), turn(2, complete=True)
    old.terminal = repaired.terminal = True
    agent._selected_state = SimpleNamespace(turns=[old, repaired])
    agent._repair_rounds_used = 1
    agent._publish_index = 0
    agent._publishing = True
    chat = Chat(SimpleNamespace(model_name='test'))
    first = asyncio.run(agent._handle_llm_interaction(chat, 'old completion output'))
    last = asyncio.run(agent._handle_llm_interaction(chat, 'output with review feedback'))
    assert first[1] is False and last[1] is True
    assert agent._publish_index == 2


def test_truncated_review_usage_is_still_charged(tmp_path, monkeypatch):
    agent, _, _, _, _ = make_reviewed(tmp_path, monkeypatch)
    agent._sampling_deadline = __import__('time').monotonic() + 30
    responses = []

    async def truncated(*args, **kwargs):
        raise ReviewResponseError('truncated', {'prompt_tokens': 15, 'completion_tokens': 20})

    with pytest.raises(ReviewResponseError):
        asyncio.run(agent._review_call(truncated, SimpleNamespace(model_name='test'), responses=responses))
    assert responses[0].usage.completion_tokens == 20


@pytest.mark.parametrize('api_base', ['http://local:8000', 'http://local:8000/v1/'])
def test_review_endpoint_accepts_both_supported_api_base_formats(api_base):
    async def post(url, **kwargs):
        assert url == 'http://local:8000/v1/chat/completions'
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {
            'choices': [{'finish_reason': 'stop', 'message': {
                'content': '{"status":"complete","findings":[],"numeric_checks":[]}'}}],
            'usage': {'completion_tokens': 8}})

    model = SimpleNamespace(api_base=api_base, model_name='test', _client=SimpleNamespace(post=post))
    result, usage = asyncio.run(review_candidate(model, 'task', {}, seed=1))
    assert result['status'] == 'complete' and usage['completion_tokens'] == 8


def test_busy_repair_keeps_the_live_state_instead_of_restoring_an_old_transcript(tmp_path, monkeypatch):
    agent, env, _, loaded, _ = make_reviewed(tmp_path, monkeypatch)
    agent._completion_repair_rounds = 1
    original_open = agent._open_session

    async def open_session(branches, index, cwd):
        session = await original_open(branches, index, cwd)
        agent._review_sessions[index] = session
        return session

    async def busy(branches, index, session, sample_id):
        return ArtifactCheckpoint(None, '/app', sample_id)

    async def review(*args, **kwargs):
        return dict(status='needs_work', findings=[], numeric_checks=[], reason='continue'), {}

    agent._open_session = open_session
    agent._save_checkpoint = busy
    monkeypatch.setattr('power_agent.reviewed_artifact_mcmc_power.review_candidate', review)
    state = asyncio.run(agent._sample_cumulative('root', Chat(SimpleNamespace(model_name='test'))))
    assert env.selected == [t.sample_id for t in state.turns] == [1, 2, 3, 4]
    assert loaded == []
