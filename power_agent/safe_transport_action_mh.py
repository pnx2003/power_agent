"""Input-logprob transport for servers with mixed token-ID batch failures.

The actor kernels are unchanged. A/B probabilities come from four input
echo rows; density echoes decode one auxiliary token charged by the existing
usage ledger. This revision must be recorded separately from native A/B
token-ID scoring because numerical prefill/decode probabilities can differ.
"""
from power_agent.action_boundary_value_mh import ActionBoundaryValueMH
from power_agent.base_reference_action_mh import BaseReferenceActionMH
from power_agent.experience_sampling_ablation import SamplingComputeLLM


class InputLogprobLLM(SamplingComputeLLM):
    async def _post_generate(self, payload):
        if payload.get('token_ids_logprob') is not None:
            raise ValueError('Safe transport forbids requested-token logprobs')
        if payload['sampling_params']['max_new_tokens'] == 0:
            payload = dict(payload, sampling_params=dict(payload['sampling_params'], max_new_tokens=1))
        return await super()._post_generate(payload)


class SafeActionBoundaryValueMH(ActionBoundaryValueMH):
    LLM_CLASS = InputLogprobLLM

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._public_value_score_backend = 'prefill_choices'
        self._action_overhead_tokens = 4

    def version(self):
        return super().version() + '-input-logprob-transport1'


class SafeBaseReferenceActionMH(BaseReferenceActionMH):
    LLM_CLASS = InputLogprobLLM

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._public_value_score_backend = 'prefill_choices'
        self._action_overhead_tokens = 6

    def version(self):
        return super().version() + '-input-logprob-transport1'
