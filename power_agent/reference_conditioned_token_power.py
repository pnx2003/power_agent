"""Frozen model, fixed demonstration context, original token auxiliary-cut MH."""

from power_agent.cost_aware_token_power import CostAwareTokenPower
from power_agent.reference_context import PublicReferenceContext


class ReferenceConditionedTokenPower(CostAwareTokenPower):
    REFERENCE_CONTEXT_CLASS = PublicReferenceContext

    def __init__(self,*args,reference_index_path,reference_mode='cross_task',
                 reference_max_chars=4096,**kwargs):
        self._reference_context=self.REFERENCE_CONTEXT_CLASS(reference_index_path,
            reference_mode,reference_max_chars)
        super().__init__(*args,**kwargs)

    @classmethod
    def name(cls):
        return 'reference-conditioned-token-power-mh'

    def version(self):
        return '2026.10.05.1-prototype'

    def _sampling_target(self):
        return 'fixed_reference_conditioned_policy_power_target_conditional_on_restore_assumptions'

    async def _run_agent_loop(self,initial_prompt,chat,original_instruction=''):
        guide,selection=self._reference_context.select(original_instruction or initial_prompt)
        self._reference_selection=selection
        self._event('reference_context_frozen',references=selection,
            mode=self._reference_context.mode,reference_chars=len(guide),
            same_context_for_p_and_q=True,updated_inside_chain=False,
            target_changed_from_unconditioned_power=True,hidden_reward_used_online=False)
        # The root prompt is committed into every reconstructed policy history.
        # Native generation AND T=1 rescoring receive this same augmented prompt.
        return await super()._run_agent_loop(initial_prompt+guide,chat,original_instruction)

    async def run(self,instruction,environment,context):
        try:
            return await super().run(instruction,environment,context)
        finally:
            details=(context.metadata or {}).get('cumulative_mcmc_power',{})
            details.update(experiment_arm='v76_reference_conditioned_token_mh_prototype',
                reference_mode=self._reference_context.mode,
                reference_selection=getattr(self,'_reference_selection',[]),
                target='p_theta(trajectory|instruction,fixed_reference_context)^alpha',
                pretrained_parameters_changed=False,
                equivalent_to_true_reward_rl_claim=False)
