"""Complete finite-vector FP64 metrics; no sampling or truncated vocabulary."""
import numpy as np


def logsoftmax64(logits):
    values=np.asarray(logits,dtype=np.float64)
    if values.ndim!=1 or not np.isfinite(values).all():
        raise ValueError('Expected one complete finite raw-logit vector')
    shifted=values-values.max()
    return shifted-np.log(np.exp(shifted).sum(dtype=np.float64))


def nonoperative_ids(vocabulary_size,base_ids,added_ids):
    operative=set(base_ids)|set(added_ids)
    if not operative<=set(range(vocabulary_size)):
        raise ValueError('Tokenizer includes an ID outside the actual model vocabulary')
    return sorted(set(range(vocabulary_size))-operative)


def full_metrics(initial_logits,RL_logits,observed_id,unmapped_ids,special_ids):
    initial=logsoftmax64(initial_logits);RL=logsoftmax64(RL_logits)
    if initial.shape!=RL.shape:raise ValueError('Both checkpoints must have the same complete vocabulary')
    p=np.exp(initial);q=np.exp(RL);mixture=np.logaddexp(initial,RL)-np.log(2.)
    result=dict(vocabulary_size=len(p),KL_initial_to_RL=float(np.dot(p,initial-RL)),
        KL_RL_to_initial=float(np.dot(q,RL-initial)),
        Jensen_Shannon=float((np.dot(p,initial-mixture)+np.dot(q,RL-mixture))/2.),
        total_variation=float(np.abs(p-q).sum()/2.),
        entropy_initial=float(-np.dot(p,initial)),entropy_RL=float(-np.dot(q,RL)),
        observed_token_id=int(observed_id),observed_token_probability_initial=float(p[observed_id]),
        observed_token_probability_RL=float(q[observed_id]),
        observed_token_logprob_initial=float(initial[observed_id]),observed_token_logprob_RL=float(RL[observed_id]),
        nonoperative_ID_count=len(unmapped_ids),nonoperative_mass_initial=float(p[unmapped_ids].sum()),
        nonoperative_mass_RL=float(q[unmapped_ids].sum()),
        probability_sum_initial=float(p.sum()),probability_sum_RL=float(q.sum()),
        normalization_dtype='float64',raw_logits_saved_dtype='float32',metrics_units='nats except TV/probability')
    result['special_token_probabilities']={name:dict(token_id=int(index),initial=float(p[index]),RL=float(q[index]))
        for name,index in special_ids.items()}
    return result
