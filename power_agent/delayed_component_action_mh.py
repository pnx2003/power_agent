"""Factorized delayed acceptance saves cross scores after proxy rejection."""
import math

from power_agent.component_reference_action_mh import ComponentReferenceActionMH
from power_agent.base_reference_action_mh import binary_success_log_potential
from power_agent.safe_transport_action_mh import InputLogprobLLM


class DelayedComponentActionMH(ComponentReferenceActionMH):
    LLM_CLASS = InputLogprobLLM

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._delayed_stage1_log_ratio = 0.
        self._delayed_stage1_passed = False

    def version(self):
        return '2026.10.11-research-delayed-component-action-mh1'

    async def _prepare_action_comparison(self,chat,prompt,current,proposed,states):
        self._delayed_stage1_passed = False
        await self._prepare_exact_comparison(*states)
        values = [self._public_values[self._value_prompt(s)] for s in states]
        potentials = [binary_success_log_potential(v,self._public_value_lambda)
                      for v in values] if self._reference_value_tilt == 'binary_success_mgf' else [self._public_value_lambda*v for v in values]
        self._delayed_stage1_log_ratio = potentials[1]-potentials[0]
        self._delayed_stage1_log_uniform = math.log(max(self._rng.random(),1e-300))
        passed = self._delayed_stage1_log_uniform < min(0.,self._delayed_stage1_log_ratio)
        self._event('delayed_acceptance_stage1',passed=passed,
            log_acceptance_ratio=self._delayed_stage1_log_ratio,
            log_uniform=self._delayed_stage1_log_uniform,
            component=proposed.extra['reference_proposal_component'],
            cross_density_requested=False)
        if not passed:
            return False
        await self._prepare_action_density(chat,prompt,current,proposed)
        self._delayed_stage1_passed = True
        return True

    def _action_log_ratio(self,current,proposed,values):
        full = super()._action_log_ratio(current,proposed,values)
        if not self._delayed_stage1_passed:
            return full  # Direct native density diagnostics before stage one.
        correction = full-self._delayed_stage1_log_ratio
        self._event('delayed_acceptance_stage2',
            log_acceptance_ratio=correction,full_mh_log_ratio=full,
            stage1_log_ratio=self._delayed_stage1_log_ratio,
            component=proposed.extra['reference_proposal_component'])
        return correction
