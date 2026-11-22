"""Independent support-history replay and original-deadline trial audit.

Physical usage and dual request-trace checks retain the round256 rules.
Only the new support/1024-boundary/8192-fallback policy is replayed here.
"""
from datetime import datetime
import json
import math
from pathlib import Path

from power_agent.code_recipe_sampling_round157 import retained_mass
from scripts.phase_trial_trace_round190 import audit_phase_trial
from scripts.audit_native_public_progress_round225 import audit_trial as audit_static


class SupportReplay:
    def __init__(self, early_enabled=True):
        self.early_enabled = early_enabled
        self.last = None

    def restore(self, prior, prompt, errors):
        context = prompt[:-len(prior)] if prior else prompt
        if prior and prompt[-len(prior):] != prior:
            errors.append(dict(kind='reply_prefix_not_retained'))
        previous = self.last
        if prior and 248069 not in prior:
            if previous is None or previous['ids'] != prior or previous['context'] != context:
                errors.append(dict(kind='resume_without_matched_support_history'))
            else:
                return dict(context=list(context), ids=list(prior), tail=list(previous['tail']),
                            trigger=previous['trigger'], trigger_at=previous['trigger_at'])
        return dict(context=list(context), ids=list(prior), tail=[], trigger=None, trigger_at=None)

    def expected(self, state, reply_cap):
        history = state['ids'];n = len(history)
        thinking = 248069 not in history
        singleton = n > 0 and n % 1024 == 0 and len(state['tail']) == 256 and all(c == 1 for c in state['tail'])
        if thinking and state['trigger'] is None:
            if self.early_enabled and singleton:
                state.update(trigger='singleton_support', trigger_at=n)
            elif n >= 8192:
                state.update(trigger='length_8192', trigger_at=n)
        native = thinking and state['trigger'] is not None
        remaining = reply_cap-n
        expected = dict(temperature=1. if native else .6, presence_penalty=0.,
            top_p=1. if native else .95, top_k=-1 if native else 20, min_p=0.,
            repetition_penalty=1., sampling_seed=None,
            max_new_tokens=min(remaining, 1024-n % 1024) if thinking and not native else remaining,
            stop_token_ids=[248044, 248046]+([248069] if thinking else []),
            skip_special_tokens=False, no_stop_trim=True)
        return expected, thinking, native

    def audit_reply(self, wire, published, *, reply_cap=80000, action_code=True,
                    reply_prefix_ids=(), pending_payload=None, unpublished_deadline_reply=False):
        errors, ids, density = [], [], []
        if not wire:
            return dict(consistent=False, errors=[dict(kind='missing_returned_wire')])
        prior = list(reply_prefix_ids)
        state = self.restore(prior, wire[0]['payload']['input_ids'], errors)
        if errors:
            return dict(consistent=False, errors=errors, published_reply_checked=False)
        last_thinking = last_native = False
        last_requested = 0
        for index, item in enumerate(wire):
            payload = item['payload'];meta = item['response']['meta_info']
            expected, thinking, native = self.expected(state, reply_cap)
            params = payload['sampling_params'];requested = expected['max_new_tokens']
            if any(params.get(k) != v for k, v in expected.items()) or params.get('json_schema') is not None:
                errors.append(dict(request=index+1, kind='wrong_full_stage_policy'))
                return dict(consistent=False, errors=errors, published_reply_checked=False)
            if payload['input_ids'] != wire[0]['payload']['input_ids']+ids:
                errors.append(dict(request=index+1, kind='changed_returned_prefix'))
            raw, tops = meta['output_token_logprobs'], meta['output_top_logprobs']
            if len(raw) != len(tops) or len(raw) > requested:
                errors.append(dict(request=index+1, kind='returned_count'))
            stage_ids = []
            for row, top in zip(raw, tops):
                if native:
                    score = float(row[0])
                else:
                    mass, count = retained_mass(top)
                    if int(row[1]) not in {int(t[1]) for t in top[:count]}:
                        errors.append(dict(request=index+1, kind='filtered_support'))
                    score = float(row[0])-math.log(mass)
                    if thinking:state['tail'] = (state['tail']+[count])[-256:]
                token = int(row[1]);stage_ids.append(token);ids.append(token)
                state['ids'].append(token);density.append(score)
            natural = thinking and bool(stage_ids) and stage_ids[-1] == 248069
            boundary = (thinking and not native and len(stage_ids) == requested
                and len(state['ids']) % 1024 == 0 and meta['finish_reason']['type'] == 'length')
            if index+1 < len(wire) and (any(t in [248044, 248046] for t in stage_ids) or not (natural or boundary)):
                errors.append(dict(request=index+1, kind='unexpected_continuation'))
            last_thinking, last_native, last_requested = thinking, native, requested
        if published is not None and (published['completion_token_ids'] != ids or any(
                len(published[k]) != len(density) or any(not math.isclose(a, b, abs_tol=1e-10)
                for a, b in zip(published[k], density))
                for k in ['base_logprobs', 'proposal_logprobs'])):
            errors.append(dict(kind='published_ids_or_density'))
        last_meta = wire[-1]['response']['meta_info']
        last_ids = [int(row[1]) for row in last_meta['output_token_logprobs']]
        natural = last_thinking and bool(last_ids) and last_ids[-1] == 248069
        boundary = (last_thinking and not last_native and len(last_ids) == last_requested
            and len(state['ids']) % 1024 == 0 and last_meta['finish_reason']['type'] == 'length')
        may_continue = (natural or boundary) and not any(t in [248044, 248046] for t in last_ids) and len(state['ids']) < reply_cap
        if pending_payload is not None:
            expected, _, _ = self.expected(state, reply_cap)
            if not may_continue or any(pending_payload['sampling_params'].get(k) != v for k, v in expected.items()):
                errors.append(dict(kind='wrong_pending_policy_or_boundary'))
            if pending_payload['input_ids'] != wire[0]['payload']['input_ids']+ids:
                errors.append(dict(kind='changed_pending_prefix'))
        elif may_continue:
            errors.append(dict(kind='missing_required_continuation'))
        if published is None and pending_payload is None and not (
                unpublished_deadline_reply and not may_continue and last_ids and last_ids[-1] in [248044, 248046]):
            errors.append(dict(kind='unexplained_unpublished_reply'))
        for item in wire+([dict(payload=pending_payload)] if pending_payload is not None else []):
            payload = item['payload']
            if (payload.get('require_reasoning') is not True or payload.get('top_logprobs_num') != 64
                    or payload.get('json_schema') is not None):
                errors.append(dict(kind='wrong_transport'))
        self.last = state
        return dict(consistent=not errors, errors=errors, requests=len(wire), returned_tokens=len(ids),
            published_reply_checked=published is not None, pending_response_unknown=pending_payload is not None,
            unpublished_deadline_reply=unpublished_deadline_reply, new_output_tokens=len(ids),
            trigger_reason=state['trigger'], trigger_at_reply_tokens=state['trigger_at'])


def audit_reply(wire, published, *, reply_cap=80000, action_code=True, reply_prefix_ids=(),
                pending_payload=None, unpublished_deadline_reply=False):
    return SupportReplay(action_code).audit_reply(wire, published, reply_cap=reply_cap,
        action_code=action_code, reply_prefix_ids=reply_prefix_ids, pending_payload=pending_payload,
        unpublished_deadline_reply=unpublished_deadline_reply)


def rows(path):
    if path.exists():
        with path.open() as stream:
            for line in stream:
                if line.endswith('\n'):yield json.loads(line)


def audit_trial(directory,arm,*,reply_cap=80000):
    if arm in ['native_stats','code_recipe']:
        return audit_static(directory,arm)
    assert arm in ['singleton_length_thought_native','chunk_length_thought_control']
    directory=Path(directory);enabled=arm=='singleton_length_thought_native'
    replay=SupportReplay(enabled)
    phase=audit_phase_trial(directory,action_code=enabled,reply_cap=reply_cap,reply_auditor=replay.audit_reply)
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
        params=body['sampling_params'];norms=[];support=[]
        for top in response['usage']['output_top_logprobs']:
            mass,count=(1.,None) if params['top_k']==-1 else retained_mass(top)
            norms.append(math.log(mass));support.append(count)
        recorded=steps.get(r['recipe_generation'],{}).get('log_normalizers',[])
        if len(recorded)!=len(norms) or any(not math.isclose(x,y,abs_tol=1e-10) for x,y in zip(recorded,norms)):
            errors.append(dict(kind='returned_density_record',serial=r['serial']))
        if steps.get(r['recipe_generation'],{}).get('retained_counts')!=support:
            errors.append(dict(kind='returned_support_record',serial=r['serial']))
    unknown=[r for r in requests if r['serial'] not in responses]
    if unknown:
        if not (deadline and charged and len(unknown)==1 and unknown[0] is requests[-1]):
            errors.append(dict(kind='unknown_request_without_final_deadline'))
        elif common.get(unknown[0]['serial']) is None or datetime.fromisoformat(common[unknown[0]['serial']]['at'])>=datetime.fromisoformat(interruptions[-1]['timestamp']):
            errors.append(dict(kind='request_after_deadline'))
        group=[r for r in requests if r['reply_serial']==unknown[0]['reply_serial']]
        if not any(r['serial'] in responses for r in group):
            request=unknown[0];prior=request['reply_prefix_ids']
            state=replay.restore(prior,request['payload']['input_ids'],errors)
            expected,_,_=replay.expected(state,reply_cap)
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
        scope='Independent singleton support-history/prefix/stage/density/charge audit; original deadline pending tail stays unknown. No fabricated published reply or task efficacy claim.')
