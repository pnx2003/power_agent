"""Replay one published reply across all of its physical chunk requests."""
import math

from power_agent.code_recipe_sampling_round157 import retained_mass
from power_agent.loop_aware_recipe_round183 import thought_loop_parameters


def audit_chunked_reply(wire, published, *, chunk_size=1024, reply_cap=80000, intervention=True,
                       reply_prefix_ids=()):
    prefix = wire[0]['payload']['input_ids']
    generated, density, errors = [], [], []
    if reply_prefix_ids and prefix[-len(reply_prefix_ids):] != list(reply_prefix_ids):
        errors.append(dict(kind='signal_prefix_not_in_request'))
    recovery_chunks = 0
    stopped = False
    for index, row in enumerate(wire):
        payload, meta = row['payload'], row['response']['meta_info']
        params = payload['sampling_params']
        expected, _ = thought_loop_parameters(list(reply_prefix_ids)+generated, 248069)
        if not intervention:
            expected = dict(temperature=.6, presence_penalty=0.)
        expected.update(top_p=.95, top_k=20, min_p=0., repetition_penalty=1., sampling_seed=None,
                        max_new_tokens=min(chunk_size, reply_cap-len(generated)))
        if any(params.get(key) != value for key, value in expected.items()):
            errors.append(dict(chunk=index+1,kind='wrong_prefix_policy',expected=expected))
        if payload['input_ids'] != prefix+generated:
            errors.append(dict(chunk=index+1,kind='changed_or_discarded_prefix'))
        if stopped:
            errors.append(dict(chunk=index+1,kind='continued_after_stop'))
        if (payload.get('require_reasoning') is not True or payload.get('top_logprobs_num') != 64
                or not isinstance(payload['input_ids'][0],int) or payload.get('json_schema') is not None):
            errors.append(dict(chunk=index+1,kind='wrong_scalar_transport'))
        raw, tops = meta['output_token_logprobs'], meta['output_top_logprobs']
        if len(raw) != len(tops):
            errors.append(dict(chunk=index+1,kind='misaligned_probabilities'))
        ids = []
        for sampled, top in zip(raw,tops):
            mass,count = retained_mass(top)
            if sampled[1] not in {entry[1] for entry in top[:count]}:
                errors.append(dict(chunk=index+1,kind='sample_outside_filter'))
            ids.append(sampled[1])
            density.append(sampled[0]-math.log(mass))
        if len(ids) > params['max_new_tokens']:
            errors.append(dict(chunk=index+1,kind='chunk_exceeds_cap'))
        generated.extend(ids)
        stopped = meta['finish_reason']['type']=='stop' or any(i in params['stop_token_ids'] for i in ids)
        recovery_chunks += expected['temperature']==1.
    if generated != published['completion_token_ids']:
        errors.append(dict(kind='published_tokens_differ_from_single_path'))
    for key in ['base_logprobs','proposal_logprobs']:
        actual = published[key]
        if len(actual)!=len(density) or any(not math.isclose(a,b,rel_tol=0.,abs_tol=1e-10)
                                           for a,b in zip(actual,density)):
            errors.append(dict(kind='published_density',field=key))
    return dict(consistent=not errors,chunks=len(wire),output_tokens=len(generated),
                recovery_chunks=recovery_chunks,errors=errors)
