import copy
import json

import pytest

from test_prefix_length_thought_recipe_round252 import model_for,run,sample
from scripts.audit_length_thought_round256 import audit_reply,audit_trial


def production_reply():
    model,_,wire=model_for([([7]*8192,'length'),([8,248069],'stop'),([9,248046],'stop')],cap=8196)
    ids,base,q,_=run(model,8196)
    return model,wire,sample(ids,base,q)


@pytest.mark.parametrize('returned',[1,2])
def test_original_deadline_preserves_pending_native_or_action_stage_without_fabricated_sample(returned):
    _,wire,_=production_reply()
    result=audit_reply(wire[:returned],None,reply_cap=8196,pending_payload=wire[returned]['payload'])
    assert result['consistent'] and result['pending_response_unknown']
    assert not result['published_reply_checked'] and result['new_output_tokens']==8192+2*(returned-1)


@pytest.mark.parametrize('mutation',['profile','prefix','allowance','missing'])
def test_wrong_or_missing_pending_continuation_is_not_accepted(mutation):
    _,wire,_=production_reply();pending=copy.deepcopy(wire[1]['payload'])
    if mutation=='profile':pending['sampling_params']['top_k']=20
    elif mutation=='prefix':pending['input_ids'][-1]=999
    elif mutation=='allowance':pending['sampling_params']['max_new_tokens']=80000
    else:pending=None
    assert not audit_reply(wire[:1],None,reply_cap=8196,pending_payload=pending)['consistent']


def write_trial(directory,model,wire,published,*,returned=None,deadline=False,poll=False):
    directory.mkdir(exist_ok=True);(directory/'agent').mkdir(exist_ok=True)
    returned=len(wire) if returned is None else returned
    count=returned+1 if returned<len(wire) else returned
    requests=[];physical=[];events=[]
    for index,item in enumerate(wire[:count]):
        requests.append(dict(serial=index+1,reply_serial=1,recipe_generation=index+1,
                             reply_prefix_ids=[],payload=item['payload']))
        if index<returned:
            meta=copy.deepcopy(item['response']['meta_info'])
            meta.update(prompt_tokens=len(item['payload']['input_ids']),
                        completion_tokens=len(meta['output_token_logprobs']))
            physical.append(dict(serial=index+1,status=200,usage=meta,
                                 sampling_params=item['payload']['sampling_params']))
    if published is not None:events.append(dict(event='sample',sample_id=1,**published))
    if deadline:events.append(dict(event='sampling_interrupted',reason='TimeoutError',
                                  timestamp='2026-10-17T12:01:00+00:00'))
    if poll:events.append(dict(event='interrupted_poll_kept_live'))
    def jsonl(path,records):path.write_text(''.join(json.dumps(r)+'\n' for r in records))
    jsonl(directory/'phase_recipe_requests_round190.jsonl',requests)
    jsonl(directory/'native_public_progress_requests_round225.jsonl',[
        dict(serial=r['serial'],at='2026-10-17T12:00:00+00:00',payload=r['payload']) for r in requests])
    jsonl(directory/'physical-rpc.jsonl',physical)
    jsonl(directory/'agent/cumulative_mcmc_events.jsonl',events)
    jsonl(directory/'agent/code_recipe_steps_round157.jsonl',model.recipe_records[:returned])
    output=sum(x['usage']['completion_tokens'] for x in physical)
    outcome=dict(output_charge=output,physical_RPC=dict(requests=count,responses=returned,
        known_output_tokens=output,known_input_tokens=sum(x['usage']['prompt_tokens'] for x in physical)),
        actor_metadata=dict(metadata=dict(cumulative_mcmc_power=dict(sampler_stop_reason='TimeoutError' if deadline else None))))
    (directory/'outcome.json').write_text(json.dumps(outcome))


def test_complete_physical_reply_and_both_independent_request_traces(tmp_path):
    model,wire,published=production_reply();write_trial(tmp_path,model,wire,published)
    result=audit_trial(tmp_path,'length_thought_native',reply_cap=8196)
    assert result['all_checked_consistent'] and result['samples_checked']==1
    assert result['physical_requests']==result['physical_responses']==3
    assert result['unknown_usage_request_serials']==[]


@pytest.mark.parametrize('returned',[0,1])
def test_no_published_reply_at_original_deadline_retains_all_known_and_unknown_usage(tmp_path,returned):
    model,wire,_=production_reply();write_trial(tmp_path,model,wire,None,returned=returned,deadline=True)
    result=audit_trial(tmp_path,'length_thought_native',reply_cap=8196)
    assert result['all_checked_consistent'] and result['samples_checked']==0
    assert result['unknown_usage_request_serials']==[returned+1]
    assert result['known_returned_tokens']==8192*returned
    if returned:assert result['interrupted_final_replies'][0]['audit']['published_reply_checked'] is False


def test_missing_deadline_proof_and_wrong_charge_are_rejected(tmp_path):
    model,wire,_=production_reply();write_trial(tmp_path,model,wire,None,returned=1)
    assert not audit_trial(tmp_path,'length_thought_native',reply_cap=8196)['all_checked_consistent']
    write_trial(tmp_path,model,wire,None,returned=1,deadline=True)
    path=tmp_path/'outcome.json';outcome=json.loads(path.read_text());outcome['output_charge']+=1;path.write_text(json.dumps(outcome))
    assert not audit_trial(tmp_path,'length_thought_native',reply_cap=8196)['all_checked_consistent']


def test_complete_returned_reply_interrupted_before_publication_is_explicit(tmp_path):
    model,wire,_=production_reply();write_trial(tmp_path,model,wire,None,deadline=True,poll=True)
    result=audit_trial(tmp_path,'length_thought_native',reply_cap=8196)
    assert result['all_checked_consistent'] and result['samples_checked']==0
    final=result['interrupted_final_replies'][0]
    assert final['all_model_requests_returned'] and final['audit']['unpublished_deadline_reply']
    assert not final['audit']['published_reply_checked']
