"""Exact logit-space compilation of the row-centered supervised value readout."""
import json


def compile_readout(model):
    raw=[w/s for w,s in zip(model['coef'],model['scale'],strict=True)]
    average=sum(raw)/len(raw)
    return dict(anchors=model['anchor_ids'],weights=[w-average for w in raw],
        offset=model['intercept']-sum(w*m for w,m in zip(raw,model['mean'],strict=True)),
        success_token=32,failure_token=33,fold=model['fold'])


class CompiledValueLogits:
    """Expose a learned value through ordinary two-token output logprobs.

    Used only for critic requests, never for the agent's native generation.
    SGLang's custom-logit processor loader accepts this serialized callable class.
    """
    @classmethod
    def to_str(cls):
        import dill
        return json.dumps(dict(callable=dill.dumps(cls).hex()))

    def __call__(self,logits,custom_param_list=None):
        import torch
        for row,params in enumerate(custom_param_list or []):
            if params is None:continue
            head=params['value_head']
            weights=torch.as_tensor(head['weights'],dtype=logits.dtype,device=logits.device)
            value_logit=torch.dot(logits[row,head['anchors']],weights)+head['offset']
            logits[row].fill_(-float('inf'))
            logits[row,head['success_token']]=value_logit
            logits[row,head['failure_token']]=0.
        return logits


class AnchorFeatureLogits:
    """Return centered anchor features with ordinary top-k output logprobs.

    Restriction changes one shared normalization constant; row centering removes
    it exactly. No token_ids_logprob or hidden-state transport is required.
    """
    @classmethod
    def to_str(cls):
        import dill
        return json.dumps(dict(callable=dill.dumps(cls).hex()))

    def __call__(self,logits,custom_param_list=None):
        for row,params in enumerate(custom_param_list or []):
            if params is None:continue
            anchors=params['anchor_ids'];retained=logits[row,anchors].clone()
            logits[row].fill_(-float('inf'));logits[row,anchors]=retained
        return logits
