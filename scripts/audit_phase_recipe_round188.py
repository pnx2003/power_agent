"""Check one phase-conditioned reply against its physical requests."""
import math

from power_agent.code_recipe_sampling_round157 import retained_mass


def audit_phase_reply(wire, published, *, reply_cap=80000, action_code=True,
                      reply_prefix_ids=(), role_stops=(248044, 248046), think_end=248069,
                      pending_payload=None, phase_parameters=None,
                      unpublished_deadline_reply=False):
    prefix = wire[0]['payload']['input_ids']
    prior = list(reply_prefix_ids)
    generated, density, errors = [], [], []
    phase = 'action' if think_end in prior else 'thinking'
    profiles = phase_parameters or dict(
        thinking=dict(temperature=1., presence_penalty=1.5, top_p=.95, top_k=20),
        action=dict(temperature=.6 if action_code else 1., presence_penalty=0. if action_code else 1.5,
                    top_p=.95, top_k=20))
    if prior and prefix[-len(prior):] != prior:
        errors.append(dict(kind='resume_prefix_missing'))
    may_continue = True
    for index, row in enumerate(wire):
        payload, meta = row['payload'], row['response']['meta_info']
        params = payload['sampling_params']
        expected = dict(profiles[phase], min_p=0., repetition_penalty=1., sampling_seed=None,
                        max_new_tokens=reply_cap-len(prior)-len(generated),
                        stop_token_ids=list(role_stops)+([think_end] if phase == 'thinking' else []),
                        skip_special_tokens=False, no_stop_trim=True)
        if not may_continue:
            errors.append(dict(stage=index+1, kind='extra_request_after_reply_end_or_cap'))
        if any(params.get(key) != value for key, value in expected.items()):
            errors.append(dict(stage=index+1, kind='wrong_phase_policy', expected=expected))
        if payload['input_ids'] != prefix+generated:
            errors.append(dict(stage=index+1, kind='changed_or_discarded_prefix'))
        if (payload.get('require_reasoning') is not True or payload.get('top_logprobs_num') != 64
                or payload.get('json_schema') is not None):
            errors.append(dict(stage=index+1, kind='wrong_transport'))
        raw, tops = meta['output_token_logprobs'], meta['output_top_logprobs']
        if len(raw) != len(tops):
            errors.append(dict(stage=index+1, kind='misaligned_probabilities'))
        ids = []
        for sampled, top in zip(raw, tops):
            filtered = not (expected['top_p']==1. and expected['top_k']==-1)
            mass, count = retained_mass(top, expected['top_p'], expected['top_k']) if filtered else (1., len(top))
            if filtered and sampled[1] not in {entry[1] for entry in top[:count]}:
                errors.append(dict(stage=index+1, kind='sample_outside_filter'))
            ids.append(sampled[1])
            density.append(sampled[0]-math.log(mass))
        if len(ids) > expected['max_new_tokens']:
            errors.append(dict(stage=index+1, kind='reply_exceeds_cap'))
        generated.extend(ids)
        may_continue = (phase == 'thinking' and bool(ids) and ids[-1] == think_end
                        and not any(i in role_stops for i in ids)
                        and len(prior)+len(generated) < reply_cap)
        phase = 'action'
    if pending_payload is not None:
        expected = dict(profiles['action'], min_p=0., repetition_penalty=1., sampling_seed=None,
            max_new_tokens=reply_cap-len(prior)-len(generated), stop_token_ids=list(role_stops),
            skip_special_tokens=False, no_stop_trim=True)
        if not may_continue:
            errors.append(dict(kind='pending_request_without_natural_thought_boundary'))
        if any(pending_payload['sampling_params'].get(k)!=v for k,v in expected.items()):
            errors.append(dict(kind='wrong_pending_action_policy', expected=expected))
        if pending_payload['input_ids']!=prefix+generated:
            errors.append(dict(kind='changed_pending_action_prefix'))
        if pending_payload.get('require_reasoning') is not True or pending_payload.get('top_logprobs_num')!=64:
            errors.append(dict(kind='wrong_pending_transport'))
    elif may_continue:
        errors.append(dict(kind='missing_action_continuation'))
    if published is not None:
        if generated != published['completion_token_ids']:
            errors.append(dict(kind='published_tokens_differ_from_single_path'))
        for key in ['base_logprobs', 'proposal_logprobs']:
            actual = published[key]
            if len(actual) != len(density) or any(not math.isclose(a,b,rel_tol=0.,abs_tol=1e-10)
                                                for a,b in zip(actual,density)):
                errors.append(dict(kind='published_density', field=key))
    elif pending_payload is None:
        if not (unpublished_deadline_reply and not may_continue and generated
                and generated[-1] in role_stops):
            errors.append(dict(kind='missing_published_reply_or_pending_request'))
    return dict(consistent=not errors, stages=len(wire), new_output_tokens=len(generated),
        published_reply_checked=published is not None, pending_response_unknown=pending_payload is not None,
        unpublished_deadline_reply=unpublished_deadline_reply,
        errors=errors)
