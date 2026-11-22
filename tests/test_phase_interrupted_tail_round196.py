import json
import math
import copy

import pytest

from scripts.phase_trial_trace_round190 import audit_phase_trial


def make_trial(directory):
    def payload(prefix,remaining,thinking):
        return dict(input_ids=prefix,require_reasoning=True,top_logprobs_num=64,
            sampling_params=dict(temperature=1. if thinking else .6,
                presence_penalty=1.5 if thinking else 0.,top_p=.95,top_k=20,min_p=0.,
                repetition_penalty=1.,sampling_seed=None,max_new_tokens=remaining,
                stop_token_ids=[248044,248046]+([248069]if thinking else[]),
                skip_special_tokens=False,no_stop_trim=True))
    def response(serial,ids):
        return dict(serial=serial,status=200,usage=dict(completion_tokens=len(ids),
            output_token_logprobs=[[math.log(.6),i,None]for i in ids],
            output_top_logprobs=[[[math.log(.6),i,None],[math.log(.36),88,None],
                                 [math.log(.04),89,None]]for i in ids],
            finish_reason=dict(type='stop')))
    requests=[dict(serial=1,reply_serial=1,recipe_generation=1,reply_prefix_ids=[],
                   payload=payload([100],80000,True)),
              dict(serial=2,reply_serial=1,recipe_generation=2,reply_prefix_ids=[],
                   payload=payload([100,10,248069],79998,False)),
              dict(serial=3,reply_serial=2,recipe_generation=3,reply_prefix_ids=[],
                   payload=payload([200,201],80000,True)),
              dict(serial=4,reply_serial=2,recipe_generation=4,reply_prefix_ids=[],
                   payload=payload([200,201,12,248069],79998,False))]
    responses=[response(1,[10,248069]),response(2,[11,248046]),response(3,[12,248069])]
    sample=dict(event='sample',sample_id=1,completion_token_ids=[10,248069,11,248046],
        base_logprobs=[math.log(.6/.96)]*4,proposal_logprobs=[math.log(.6/.96)]*4)
    events=[sample,dict(event='sampling_interrupted',reason='TimeoutError')]
    outcome=dict(output_charge=6,actor_metadata=dict(metadata=dict(
        cumulative_mcmc_power=dict(sampler_stop_reason='TimeoutError',sampling_budget_sec=900))))
    (directory/'agent').mkdir()
    def write_all():
        for filename,rows in [('phase_recipe_requests_round190.jsonl',requests),
                              ('physical-rpc.jsonl',responses),
                              ('agent/cumulative_mcmc_events.jsonl',events)]:
            (directory/filename).write_text(''.join(json.dumps(row)+'\n'for row in rows))
        (directory/'outcome.json').write_text(json.dumps(outcome))
    write_all()
    return requests,responses,events,outcome,write_all


def test_budget_interrupted_tail_keeps_known_tokens_and_unknown_response_separate(tmp_path):
    make_trial(tmp_path)
    result=audit_phase_trial(tmp_path)
    assert result['all_published_checks_consistent'] and result['replies_checked']==1
    assert result['physical_requests']==4 and result['physical_responses']==3
    assert result['unknown_usage_request_serials']==[4]
    assert result['known_returned_tokens_charged']
    tail=result['interrupted_final_replies'][0]
    assert tail['known_unpublished_tokens']==2 and tail['unknown_response_max_new_tokens']==79998
    assert tail['audit']['consistent'] and not tail['audit']['published_reply_checked']
    assert tail['audit']['pending_response_unknown']


@pytest.mark.parametrize('mutation',['prefix','cap','not_deadline','charge','missing_earlier_sample'])
def test_interrupted_tail_does_not_conceal_policy_or_publication_errors(tmp_path,mutation):
    requests,_,events,outcome,write_all=make_trial(tmp_path)
    if mutation=='prefix':requests[-1]['payload']['input_ids']=[200,201]
    if mutation=='cap':requests[-1]['payload']['sampling_params']['max_new_tokens']=80000
    if mutation=='not_deadline':
        events[-1]['reason']='RuntimeError'
        outcome['actor_metadata']['metadata']['cumulative_mcmc_power']['sampler_stop_reason']='RuntimeError'
    if mutation=='charge':outcome['output_charge']=4
    if mutation=='missing_earlier_sample':events.pop(0)
    write_all()
    assert not audit_phase_trial(tmp_path)['all_published_checks_consistent']


def complete_poll_trial(directory):
    requests,responses,events,outcome,write_all=make_trial(directory)
    last=copy.deepcopy(responses[1]);last['serial']=4
    last['usage']['output_token_logprobs'][0][1]=13
    last['usage']['output_top_logprobs'][0][0][1]=13
    responses.append(last)
    events.append(dict(event='interrupted_poll_kept_live'))
    outcome['output_charge']=8
    steps=[dict(generation=i,log_normalizers=[math.log(.96)]*2)for i in range(1,5)]
    def write_complete():
        write_all()
        (directory/'agent/code_recipe_steps_round157.jsonl').write_text(
            ''.join(json.dumps(row)+'\n'for row in steps))
    write_complete()
    return responses,events,outcome,steps,write_complete


def test_completed_model_reply_interrupted_while_empty_polling_is_not_a_fake_sample(tmp_path):
    complete_poll_trial(tmp_path)
    result=audit_phase_trial(tmp_path)
    assert result['all_published_checks_consistent']and result['replies_checked']==1
    assert result['physical_requests']==result['physical_responses']==4
    assert result['unknown_usage_request_serials']==[]and result['known_returned_tokens_charged']
    tail=result['interrupted_final_replies'][0]
    assert tail['known_unpublished_tokens']==4 and tail['pending_request_serial']is None
    assert tail['all_model_requests_returned']and tail['generation_density_records_checked']
    assert not tail['audit']['published_reply_checked']and tail['audit']['unpublished_deadline_reply']


@pytest.mark.parametrize('mutation',['not_poll','density','not_role_end','not_deadline'])
def test_completed_unpublished_reply_requires_real_poll_deadline_and_recorded_densities(tmp_path,mutation):
    responses,events,outcome,steps,write_all=complete_poll_trial(tmp_path)
    if mutation=='not_poll':events.pop()
    if mutation=='density':steps[-1]['log_normalizers'][-1]=0.
    if mutation=='not_role_end':
        responses[-1]['usage']['output_token_logprobs'][-1][1]=66
        responses[-1]['usage']['output_top_logprobs'][-1][0][1]=66
        responses[-1]['usage']['finish_reason']['type']='length'
    if mutation=='not_deadline':
        events[-2]['reason']='RuntimeError'
        outcome['actor_metadata']['metadata']['cumulative_mcmc_power']['sampler_stop_reason']='RuntimeError'
    write_all()
    assert not audit_phase_trial(tmp_path)['all_published_checks_consistent']
