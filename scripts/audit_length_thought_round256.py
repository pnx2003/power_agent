"""Original-deadline aware independent audit of length-conditioned trials."""
from datetime import datetime
import json
import math
from pathlib import Path

from power_agent.code_recipe_sampling_round157 import retained_mass
from power_agent.length_thought_audit_round252 import audit_length_thought_reply
from scripts.phase_trial_trace_round190 import audit_phase_trial
from scripts.audit_native_public_progress_round225 import audit_trial as audit_static


def expected_request(history,reply_cap,enabled):
    thinking=248069 not in history
    short=thinking and len(history)<8192
    native=thinking and not short and enabled
    remaining=reply_cap-len(history)
    return dict(temperature=1. if native else .6,presence_penalty=0.,
        top_p=1. if native else .95,top_k=-1 if native else 20,min_p=0.,
        repetition_penalty=1.,sampling_seed=None,
        max_new_tokens=min(remaining,8192-len(history)) if short else remaining,
        stop_token_ids=[248044,248046]+([248069] if thinking else []),
        skip_special_tokens=False,no_stop_trim=True)


def audit_reply(wire,published,*,reply_cap=80000,action_code=True,
                reply_prefix_ids=(),pending_payload=None,unpublished_deadline_reply=False):
    prior=list(reply_prefix_ids)
    ids=[];density=[];policy_errors=[]
    for item in wire:
        meta=item['response']['meta_info'];params=item['payload']['sampling_params']
        expected=expected_request(prior+ids,reply_cap,action_code)
        if any(params.get(k)!=v for k,v in expected.items()) or params.get('json_schema') is not None:
            policy_errors.append(dict(kind='wrong_full_stage_policy'))
        for row,top in zip(meta['output_token_logprobs'],meta['output_top_logprobs']):
            mass=1. if params['top_k']==-1 else retained_mass(top)[0]
            ids.append(int(row[1]));density.append(float(row[0])-math.log(mass))
    source=published if published is not None else dict(completion_token_ids=ids,
        base_logprobs=density,proposal_logprobs=density)
    result=audit_length_thought_reply(wire,source,reply_cap=reply_cap,prior=prior,enabled=action_code)
    errors=result['errors'];errors.extend(policy_errors);last=wire[-1]
    before=prior+ids[:-len(last['response']['meta_info']['output_token_logprobs'])] if last['response']['meta_info']['output_token_logprobs'] else prior+ids
    thinking=248069 not in before
    last_ids=[int(row[1]) for row in last['response']['meta_info']['output_token_logprobs']]
    remaining=reply_cap-len(prior)-len(ids)
    natural=thinking and bool(last_ids) and last_ids[-1]==248069
    boundary=(thinking and len(before)<8192 and len(before)+len(last_ids)==8192
              and last['response']['meta_info']['finish_reason']['type']=='length')
    may_continue=(natural or boundary) and not any(t in [248044,248046] for t in last_ids) and remaining>0
    if pending_payload is not None:
        expected=expected_request(prior+ids,reply_cap,action_code)
        if not may_continue or any(pending_payload['sampling_params'].get(k)!=v for k,v in expected.items()):
            errors.append(dict(kind='wrong_pending_policy_or_boundary'))
        if pending_payload['input_ids']!=wire[0]['payload']['input_ids']+ids:
            errors.append(dict(kind='changed_pending_prefix'))
    elif may_continue:
        errors.append(dict(kind='missing_required_continuation'))
    if published is None and pending_payload is None and not (
        unpublished_deadline_reply and not may_continue and last_ids and last_ids[-1] in [248044,248046]):
        errors.append(dict(kind='unexplained_unpublished_reply'))
    for item in wire+([dict(payload=pending_payload)] if pending_payload is not None else []):
        payload=item['payload']
        if payload.get('require_reasoning') is not True or payload.get('top_logprobs_num')!=64 or payload.get('json_schema') is not None:
            errors.append(dict(kind='wrong_transport'))
    result.update(consistent=not errors,published_reply_checked=published is not None,
        pending_response_unknown=pending_payload is not None,unpublished_deadline_reply=unpublished_deadline_reply,
        new_output_tokens=len(ids))
    return result


def rows(path):
    if path.exists():
        with path.open() as stream:
            for line in stream:
                if line.endswith('\n'):yield json.loads(line)


def audit_trial(directory,arm,*,reply_cap=80000):
    if arm in ['native_stats','code_recipe']:
        return audit_static(directory,arm)
    assert arm in ['length_thought_native','split_length_code_control']
    directory=Path(directory);enabled=arm=='length_thought_native'
    phase=audit_phase_trial(directory,action_code=enabled,reply_cap=reply_cap,reply_auditor=audit_reply)
    errors=list(phase['errors'])
    requests=list(rows(directory/'phase_recipe_requests_round190.jsonl'))
    common={r['serial']:r for r in rows(directory/'native_public_progress_requests_round225.jsonl')}
    responses={r['serial']:r for r in rows(directory/'physical-rpc.jsonl')}
    events=list(rows(directory/'agent/cumulative_mcmc_events.jsonl'))
    samples=[e for e in events if e.get('event')=='sample']
    steps={r['generation']:r for r in rows(directory/'agent/code_recipe_steps_round157.jsonl')}
    outcome=json.loads((directory/'outcome.json').read_text());rpc=outcome['physical_RPC']
    stop=(outcome.get('actor_metadata') or {}).get('metadata',{}).get('cumulative_mcmc_power',{}).get('sampler_stop_reason')
    interruptions=[e for e in events if e.get('event')=='sampling_interrupted' and e.get('reason')==stop]
    deadline=stop in ['TimeoutError','SamplingBudgetExhausted'] and bool(interruptions)
    known=sum(r['usage'].get('completion_tokens',0) for r in responses.values())
    inputs=sum(r['usage'].get('prompt_tokens',0) for r in responses.values())
    charged=outcome['output_charge']==known
    if not charged or len(requests)!=rpc['requests'] or len(responses)!=rpc['responses'] or known!=rpc['known_output_tokens'] or inputs!=rpc['known_input_tokens']:
        errors.append(dict(kind='physical_usage_reconciliation'))
    for r in requests:
        body=r['payload'];other=common.get(r['serial'])
        if other is None or other['payload']!=body:
            errors.append(dict(kind='independent_request_trace_disagreement',serial=r['serial']))
        if body.get('require_reasoning') is not True or body.get('top_logprobs_num')!=64 or not isinstance(body['input_ids'][0],int):
            errors.append(dict(kind='request_transport',serial=r['serial']))
        response=responses.get(r['serial'])
        if response is None:
            continue
        if response['sampling_params']!=body['sampling_params'] or response['status']!=200:
            errors.append(dict(kind='request_response_pair',serial=r['serial']))
        params=body['sampling_params'];norms=[]
        for top in response['usage']['output_top_logprobs']:
            mass=1. if params['top_k']==-1 else retained_mass(top)[0]
            norms.append(math.log(mass))
        recorded=steps.get(r['recipe_generation'],{}).get('log_normalizers',[])
        if len(recorded)!=len(norms) or any(not math.isclose(x,y,abs_tol=1e-10) for x,y in zip(recorded,norms)):
            errors.append(dict(kind='returned_density_record',serial=r['serial']))
    unknown=[r for r in requests if r['serial'] not in responses]
    if unknown:
        if not (deadline and charged and len(unknown)==1 and unknown[0] is requests[-1]):
            errors.append(dict(kind='unknown_request_without_final_deadline'))
        elif common.get(unknown[0]['serial']) is None or datetime.fromisoformat(common[unknown[0]['serial']]['at'])>=datetime.fromisoformat(interruptions[-1]['timestamp']):
            errors.append(dict(kind='request_after_deadline'))
        group=[r for r in requests if r['reply_serial']==unknown[0]['reply_serial']]
        if not any(r['serial'] in responses for r in group):
            request=unknown[0];prior=request['reply_prefix_ids'];expected=expected_request(prior,reply_cap,enabled)
            if group!=[request] or any(request['payload']['sampling_params'].get(k)!=v for k,v in expected.items()):
                errors.append(dict(kind='unreturned_first_stage_policy'))
    returned_steps={r['recipe_generation'] for r in requests if r['serial'] in responses}
    if set(steps)!=returned_steps:
        errors.append(dict(kind='returned_density_record_count'))
    checked=bool(requests) and not errors and (bool(samples) or (
        deadline and charged and (bool(unknown) or bool(phase['interrupted_final_replies']))))
    return dict(arm=arm,all_checked_consistent=checked,physical_requests=len(requests),
        physical_responses=len(responses),samples_checked=phase['replies_checked'],
        known_returned_tokens_charged=charged,known_returned_tokens=known,
        unknown_usage_request_serials=[r['serial'] for r in unknown],
        interrupted_final_replies=phase['interrupted_final_replies'],errors=errors,
        scope='Independent full returned-prefix/stage/density/charge audit; original deadline pending tail stays unknown. No fabricated published reply or task efficacy claim.')
