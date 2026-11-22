"""Independent complete-reply wire check for support/length diagnostics.

An optional initial Code checkpoint is reconstructed from its original raw
and top64 telemetry. This helper does not replace a task deadline/resource
or complete-trial audit.
"""
import math
from power_agent.code_recipe_sampling_round157 import retained_mass


def audit_singleton_length_reply(wire, sample, *, reply_cap=80000, prior_meta=None,
                                 early_enabled=True):
    errors, prior, tail = [], [], []
    if prior_meta is not None:
        raw, tops = prior_meta['output_token_logprobs'], prior_meta['output_top_logprobs']
        if len(raw) != len(tops):
            errors.append(dict(kind='checkpoint_telemetry_count'))
        for row, top in zip(raw, tops):
            n = len(prior)
            would_trigger = n >= 8192 or (early_enabled and n > 0 and n % 1024 == 0
                and len(tail) == 256 and all(c == 1 for c in tail))
            if would_trigger or int(row[1]) in [248069, 248044, 248046]:
                errors.append(dict(kind='checkpoint_already_closed_or_intervened'))
            _, count = retained_mass(top)
            if int(row[1]) not in {int(t[1]) for t in top[:count]}:
                errors.append(dict(kind='checkpoint_filtered_support'))
            prior.append(int(row[1]))
            tail = (tail+[count])[-256:]
    generated, scores = [], []
    initial = wire[0]['payload']['input_ids'] if wire else []
    if prior and initial[-len(prior):] != prior:
        errors.append(dict(kind='checkpoint_prompt_mismatch'))
    trigger, trigger_at = None, None
    for index, item in enumerate(wire):
        payload, meta = item['payload'], item['response']['meta_info']
        params = payload['sampling_params']
        current = prior+generated
        n = len(current)
        thinking = 248069 not in current
        if thinking and trigger is None:
            if early_enabled and n > 0 and n % 1024 == 0 and len(tail) == 256 and all(c == 1 for c in tail):
                trigger, trigger_at = 'singleton_support', n
            elif n >= 8192:
                trigger, trigger_at = 'length_8192', n
        native = thinking and trigger is not None
        expected = dict(temperature=1. if native else .6, top_p=1. if native else .95,
                        top_k=-1 if native else 20, presence_penalty=0.,
                        repetition_penalty=1., min_p=0., sampling_seed=None)
        requested = reply_cap-n
        if thinking and not native:
            requested = min(requested, 1024-n % 1024)
        if params['max_new_tokens'] != requested or any(params[k] != v for k, v in expected.items()):
            errors.append(dict(request=index+1, kind='policy_or_remaining_cap'))
        stops = [248044, 248046]+([248069] if thinking else [])
        if params['stop_token_ids'] != stops or payload['input_ids'] != initial+generated:
            errors.append(dict(request=index+1, kind='retained_prefix_or_natural_stops'))
        raw, tops = meta['output_token_logprobs'], meta['output_top_logprobs']
        if len(raw) != len(tops) or len(raw) > requested:
            errors.append(dict(request=index+1, kind='returned_count'))
        for row, top in zip(raw, tops):
            if native:
                score = float(row[0])
            else:
                mass, count = retained_mass(top)
                if int(row[1]) not in {int(t[1]) for t in top[:count]}:
                    errors.append(dict(request=index+1, kind='filtered_support'))
                score = float(row[0])-math.log(mass)
                if thinking:
                    tail = (tail+[count])[-256:]
            generated.append(int(row[1]))
            scores.append(score)
        ids = [int(row[1]) for row in raw]
        if index+1 < len(wire):
            natural = thinking and bool(ids) and ids[-1] == 248069
            boundary = thinking and not native and len(ids) == requested and meta['finish_reason']['type'] == 'length'
            if any(i in [248044, 248046] for i in ids) or not (natural or boundary):
                errors.append(dict(request=index+1, kind='unexpected_continuation'))
    if (sample['completion_token_ids'] != generated or any(len(sample[k]) != len(scores)
            or any(not math.isclose(a, b, abs_tol=1e-10) for a, b in zip(sample[k], scores))
            for k in ['base_logprobs', 'proposal_logprobs'])):
        errors.append(dict(kind='published_ids_or_density'))
    return dict(consistent=not errors, requests=len(wire), returned_tokens=len(generated),
                trigger_reason=trigger, trigger_at_reply_tokens=trigger_at, errors=errors)
