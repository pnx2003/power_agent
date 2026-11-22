"""Future-trial request tracing and physical-stage/sample reconciliation."""
import json
import math
from collections import defaultdict
from pathlib import Path

from scripts.audit_phase_recipe_round188 import audit_phase_reply
from power_agent.code_recipe_sampling_round157 import retained_mass


def instrument_driver(source):
    marker = "                req.extensions['tb153_scalar']=isinstance(body.get('input_ids',[None])[0],int)"
    assert source.count(marker) == 1
    addition = """
                if hasattr(self, 'phase_reply_serial'):
                    with (directory / 'phase_recipe_requests_round190.jsonl').open('a') as stream:
                        stream.write(json.dumps(dict(serial=stats['requests'],
                            reply_serial=self.phase_reply_serial, recipe_generation=len(self.recipe_records)+1,
                            reply_prefix_ids=self.phase_existing_reply_ids, payload=body))+'\\n')"""
    return source.replace(marker, marker+addition)


def lines(path):
    if Path(path).exists():
        with Path(path).open() as stream:
            for line in stream:
                yield json.loads(line)


def audit_phase_trial(directory, *, action_code=True, reply_cap=80000, reply_auditor=None):
    directory = Path(directory)
    check_reply = reply_auditor or audit_phase_reply
    requests = list(lines(directory/'phase_recipe_requests_round190.jsonl'))
    responses = {row['serial']: row for row in lines(directory/'physical-rpc.jsonl')}
    events = list(lines(directory/'agent/cumulative_mcmc_events.jsonl'))
    samples = [row for row in events
               if row.get('event') == 'sample']
    outcome_path = directory/'outcome.json'
    outcome = json.loads(outcome_path.read_text()) if outcome_path.exists() else {}
    budget = (outcome.get('actor_metadata') or {}).get('metadata', {}).get('cumulative_mcmc_power', {})
    stop = budget.get('sampler_stop_reason')
    deadline_stop = (stop in ['TimeoutError', 'SamplingBudgetExhausted']
        and any(e.get('event')=='sampling_interrupted' and e.get('reason')==stop for e in events))
    interrupted_poll = any(e.get('event')=='interrupted_poll_kept_live' for e in events)
    density_records = {r['generation']:r for r in lines(directory/'agent/code_recipe_steps_round157.jsonl')}
    known_tokens = sum(r.get('usage', {}).get('completion_tokens', 0) for r in responses.values())
    known_charge = outcome.get('output_charge')==known_tokens if 'output_charge' in outcome else None
    groups = defaultdict(list)
    for request in requests:
        groups[request['reply_serial']].append(request)
    records, errors, used_samples, completed_prefixes = [], [], set(), []
    unknown_usage_requests = []
    interrupted_replies = []
    for serial, group in groups.items():
        prior = group[0]['reply_prefix_ids']
        wire = []
        for request in group:
            response = responses.get(request['serial'])
            if response is None or 'output_token_logprobs' not in response.get('usage', {}):
                unknown_usage_requests.append(request['serial'])
                continue
            if response['status'] == 200:
                wire.append(dict(payload=request['payload'], response=dict(meta_info=response['usage'])))
        if not wire:
            continue
        new_ids = [row[1] for stage in wire for row in stage['response']['meta_info']['output_token_logprobs']]
        full_ids = prior+new_ids
        match = next((index for index, sample in enumerate(samples)
                      if index not in used_samples and sample['completion_token_ids'] == full_ids), None)
        if match is None:
            pending = [r for r in group if r['serial'] not in responses]
            if (serial==requests[-1]['reply_serial'] and deadline_stop and known_charge
                    and len(pending)==1 and pending[0] is group[-1]):
                audit = check_reply(wire, None, reply_cap=reply_cap, action_code=action_code,
                    reply_prefix_ids=prior, pending_payload=pending[0]['payload'])
                interrupted_replies.append(dict(reply_serial=serial, known_unpublished_tokens=len(new_ids),
                    pending_request_serial=pending[0]['serial'], sampling_stop_reason=stop,
                    unknown_response_max_new_tokens=pending[0]['payload']['sampling_params']['max_new_tokens'],
                    audit=audit))
                errors.extend(dict(reply_serial=serial, **error) for error in audit['errors'])
                continue
            if (serial==requests[-1]['reply_serial'] and deadline_stop and known_charge
                    and not pending and interrupted_poll):
                audit=check_reply(wire,None,reply_cap=reply_cap,action_code=action_code,
                    reply_prefix_ids=prior,unpublished_deadline_reply=True)
                for request in group:
                    meta=responses[request['serial']]['usage']
                    params=request['payload']['sampling_params']
                    norms=[]
                    for top in meta['output_top_logprobs']:
                        mass=(1. if params['top_p']==1. and params['top_k']==-1 else
                              retained_mass(top,params['top_p'],params['top_k'])[0])
                        norms.append(math.log(mass))
                    actual=density_records.get(request['recipe_generation'],{}).get('log_normalizers',[])
                    if len(actual)!=len(norms) or any(not math.isclose(x,y,rel_tol=0.,abs_tol=1e-10)
                                                    for x,y in zip(actual,norms)):
                        audit['errors'].append(dict(kind='unpublished_generation_density_record',
                            request_serial=request['serial']))
                audit['consistent']=not audit['errors']
                interrupted_replies.append(dict(reply_serial=serial,known_unpublished_tokens=len(new_ids),
                    pending_request_serial=None,sampling_stop_reason=stop,
                    interruption_site='empty_poll_after_complete_model_reply',all_model_requests_returned=True,
                    generation_density_records_checked=True,audit=audit))
                errors.extend(dict(reply_serial=serial,**error)for error in audit['errors'])
                continue
            errors.append(dict(reply_serial=serial, kind='returned_reply_without_published_sample',
                               returned_tokens=len(new_ids)))
            continue
        used_samples.add(match)
        sample = samples[match]
        published = dict(completion_token_ids=sample['completion_token_ids'][len(prior):],
            base_logprobs=sample['base_logprobs'][len(prior):],
            proposal_logprobs=sample['proposal_logprobs'][len(prior):])
        audit = check_reply(wire, published, reply_cap=reply_cap, action_code=action_code,
                                  reply_prefix_ids=prior)
        if prior:
            earlier = next((item for item in completed_prefixes if item['ids'] == prior
                            and wire[0]['payload']['input_ids'] == item['prompt']+prior), None)
            if earlier is None:
                audit['errors'].append(dict(kind='resume_not_linked_to_previous_physical_reply'))
            else:
                for key in ['base_logprobs', 'proposal_logprobs']:
                    if sample[key][:len(prior)] != earlier[key]:
                        audit['errors'].append(dict(kind='changed_prior_density', field=key))
        audit['consistent'] = not audit['errors']
        completed_prefixes.append(dict(ids=full_ids,
            prompt=wire[0]['payload']['input_ids'][:-len(prior)] if prior else wire[0]['payload']['input_ids'],
            base_logprobs=sample['base_logprobs'], proposal_logprobs=sample['proposal_logprobs']))
        records.append(dict(reply_serial=serial, sample_id=sample.get('sample_id'), audit=audit))
        errors.extend(dict(reply_serial=serial, **error) for error in audit['errors'])
    if len(used_samples) != len(samples):
        errors.append(dict(kind='samples_without_physical_reply', count=len(samples)-len(used_samples)))
    return dict(all_published_checks_consistent=(not errors) if requests and samples else None,
        replies_checked=len(records),
        physical_requests=len(requests), physical_responses=len(responses),
        known_returned_tokens_charged=known_charge, interrupted_final_replies=interrupted_replies,
        unknown_usage_request_serials=unknown_usage_requests, records=records, errors=errors,
        scope='Future phase trials only. Unknown usage remains unknown; task grades/resources/cleanup require separate original-verifier audit.')
