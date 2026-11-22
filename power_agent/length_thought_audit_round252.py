"""Independent wire replay for the length-conditioned thought policy."""
import math
from power_agent.code_recipe_sampling_round157 import retained_mass


def audit_length_thought_reply(wire,sample,*,reply_cap=80000,prior=(),enabled=True):
    generated, scores = [], []
    errors = []
    initial = wire[0]['payload']['input_ids'] if wire else []
    for index, item in enumerate(wire):
        payload, meta = item['payload'], item['response']['meta_info']
        params = payload['sampling_params']
        history = list(prior)+generated
        thinking = 248069 not in history
        short = thinking and len(history)<8192
        native = thinking and not short and enabled
        expected = dict(temperature=1. if native else .6,top_p=1. if native else .95,
                        top_k=-1 if native else 20,presence_penalty=0.,sampling_seed=None)
        remaining = reply_cap-len(history)
        requested = min(remaining,8192-len(history)) if short else remaining
        if params['max_new_tokens']!=requested or any(params[k]!=v for k,v in expected.items()):
            errors.append(dict(request=index+1,kind='prefix_policy_or_remaining_cap'))
        stops = [248044,248046]+([248069] if thinking else [])
        if params['stop_token_ids']!=stops or payload['input_ids']!=initial+generated:
            errors.append(dict(request=index+1,kind='prefix_or_natural_stops'))
        raw, tops = meta['output_token_logprobs'],meta['output_top_logprobs']
        if len(raw)!=len(tops) or len(raw)>requested:
            errors.append(dict(request=index+1,kind='returned_count'))
        for row, top in zip(raw,tops):
            if native:
                score=float(row[0])
            else:
                mass,count=retained_mass(top)
                if int(row[1]) not in {int(t[1]) for t in top[:count]}:
                    errors.append(dict(request=index+1,kind='filtered_support'))
                score=float(row[0])-math.log(mass)
            generated.append(int(row[1]))
            scores.append(score)
        ids = [int(row[1]) for row in raw]
        if index+1<len(wire):
            natural = thinking and bool(ids) and ids[-1]==248069
            boundary = short and len(ids)==requested and meta['finish_reason']['type']=='length'
            if any(i in [248044,248046] for i in ids) or not (natural or boundary):
                errors.append(dict(request=index+1,kind='unexpected_continuation'))
    published = (sample['completion_token_ids']==generated and all(
        len(sample[k])==len(scores) and all(math.isclose(x,y,abs_tol=1e-10) for x,y in zip(sample[k],scores))
        for k in ['base_logprobs','proposal_logprobs']))
    if not published:
        errors.append(dict(kind='published_ids_or_density'))
    return dict(consistent=not errors,requests=len(wire),returned_tokens=len(generated),
                published_reply_checked=True,errors=errors)
