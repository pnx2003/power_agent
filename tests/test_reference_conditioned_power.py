import asyncio
import json

import pytest

from power_agent.cost_aware_token_power import CostAwareTokenPower
from power_agent.reference_conditioned_token_power import ReferenceConditionedTokenPower
from power_agent.reference_context import PublicReferenceContext
from scripts.prove_reference_power_sampling import verify
from scripts.run_tb21_v75_cost_aware_token_power import build_config


def index(tmp_path):
    path=tmp_path/'index.json'
    records=[dict(task_name='csv',instruction='Process invoice CSV files and check totals.',
        source='public-reference',decision_excerpts='Inspect CSV columns, preserve totals and write output.'),
        dict(task_name='json',instruction='Parse JSON objects and preserve nested fields.',
        source='public-reference',decision_excerpts='Inspect JSON structure before editing fields.')]
    path.write_text(json.dumps(dict(records=records)))
    return path,records


def test_same_task_reference_and_cross_task_exclusion(tmp_path):
    path,records=index(tmp_path)
    query=records[0]['instruction']
    guide,selected=PublicReferenceContext(path,'same_task').select(query)
    assert selected[0]['task_name']=='csv' and selected[0]['same_task']
    assert 'Inspect CSV columns' in guide
    guide,selected=PublicReferenceContext(path,'cross_task').select(query)
    assert all(r['task_name']!='csv' and not r['same_task'] for r in selected)


def test_prompt_bound_and_fixed_index_snapshot(tmp_path):
    path,records=index(tmp_path);records[0]['decision_excerpts']='long strategy '*2000
    path.write_text(json.dumps(dict(records=records)))
    context=PublicReferenceContext(path,'same_task',512)
    path.write_text(json.dumps(dict(records=[])))
    guide,_=context.select(records[0]['instruction'])
    assert len(guide)<=512 and guide


def test_same_augmented_root_prompt_reaches_original_mh_loop(tmp_path,monkeypatch):
    path,records=index(tmp_path)
    agent=object.__new__(ReferenceConditionedTokenPower)
    agent._reference_context=PublicReferenceContext(path,'same_task')
    events=[];agent._event=lambda name,**values:events.append((name,values))
    calls=[]
    async def original(self,prompt,chat,original_instruction):
        calls.append((prompt,chat,original_instruction))
    monkeypatch.setattr(CostAwareTokenPower,'_run_agent_loop',original)
    chat=object();instruction=records[0]['instruction']
    asyncio.run(agent._run_agent_loop('initial task prompt',chat,instruction))
    assert len(calls)==1 and calls[0][1:] == (chat,instruction)
    assert 'initial task prompt' in calls[0][0] and 'Inspect CSV columns' in calls[0][0]
    assert events[0][1]['same_context_for_p_and_q']
    assert not events[0][1]['updated_inside_chain']


def test_actual_instance_keeps_token_mh_and_disables_final_reranking(tmp_path,monkeypatch):
    path,_=index(tmp_path);monkeypatch.setenv('OPENAI_API_KEY','test-only-no-network')
    config=build_config(.5);a=config.agents[0]
    agent=ReferenceConditionedTokenPower(logs_dir=tmp_path,model_name=a.model_name,
        reference_index_path=path,**a.kwargs)
    assert agent._fixed_alpha==2 and agent._proposal_temperature==.5
    assert agent._transition_cache_size==0 and not agent._final_candidate_selection
    assert not agent.REVIEW_ENABLED and not agent._exact_stop_search_on_terminal


def test_finite_math_identities():
    result=verify()
    toy=result['two_outcome_counterexample']
    assert toy['power2_success'] < toy['base_success'] < toy['base_pass4']
    invariant=result['fixed_target_proposal_invariance']
    assert invariant['reference_proposal_only_stationary_success']==invariant['original_power_success']
