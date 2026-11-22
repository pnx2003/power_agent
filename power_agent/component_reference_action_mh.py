"""Mixture of reversible component kernels, with fewer cross-context scores."""
import math

from power_agent.experience_sampling_ablation import SamplingComputeLLM
from power_agent.base_reference_action_mh import (
    BaseReferenceActionMH, binary_success_log_potential,
)


def component_acceptance_ratio(p0_current,p0_proposed,qm_current,qm_proposed,
                               potential_current,potential_proposed,component):
    value=potential_proposed-potential_current
    if component=='original':return value
    if component!='memory':raise ValueError('Unknown proposal component')
    return value+p0_proposed-p0_current+qm_current-qm_proposed


class OneTokenPrefillLLM(SamplingComputeLLM):
    async def _post_generate(self,payload):
        # A score still uses input-token logprobs. Its one auxiliary decoded
        # token is ignored for the density and charged by the inherited usage
        # ledger. Avoid the zero-decode prefill path in this new revision.
        if payload['sampling_params']['max_new_tokens']==0:
            payload=dict(payload,sampling_params=dict(payload['sampling_params'],max_new_tokens=1))
        return await super()._post_generate(payload)


class ComponentReferenceActionMH(BaseReferenceActionMH):
    LLM_CLASS=OneTokenPrefillLLM

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self._public_value_score_backend='prefill_choices'
        # Four A/B echo rows plus at most two cross-context density scores.
        self._action_overhead_tokens=6

    def version(self):return '2026.10.11-research-component-reference-action-mh1'

    def _sampling_target(self):
        return super()._sampling_target()+'; random mixture of component MH kernels'

    async def _prepare_action_density(self,chat,prompt,current,proposed):
        component=proposed.extra['reference_proposal_component']
        if component=='memory' and self._proposal_guide:
            return await super()._prepare_action_density(chat,prompt,current,proposed)
        anchor=proposed.extra.get('reference_reasoning_anchor_tokens',0)
        pc=math.fsum(current.extra['target_logprobs'][anchor:])
        pp=math.fsum(proposed.extra['target_logprobs'][anchor:])
        self._action_density=dict(p0_current=pc,p0_proposed=pp,qm_current=pc,qm_proposed=pp)

    def _action_log_ratio(self,current,proposed,values):
        potentials=[binary_success_log_potential(v,self._public_value_lambda) for v in values] if self._reference_value_tilt=='binary_success_mgf' else [self._public_value_lambda*v for v in values]
        component=proposed.extra['reference_proposal_component']
        ratio=component_acceptance_ratio(**self._action_density,
            potential_current=potentials[0],potential_proposed=potentials[1],component=component)
        self._event('original_reference_density_comparison',**self._action_density,
            mixture_weight=self._experience_proposal_weight,sampled_component=component,
            value_tilt=self._reference_value_tilt,public_log_potentials=potentials,
            frozen_original_reasoning_tokens=proposed.extra.get('reference_reasoning_anchor_tokens',0),
            log_acceptance_ratio=ratio,mixture_density_used=False,
            component_kernel_mixture=True,density_requests_so_far=self._density_requests,
            critic_backend=self._public_value_score_backend)
        return ratio
