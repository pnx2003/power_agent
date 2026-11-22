"""Original primary/future policy, experience-only proposal, ordinal selection."""
from power_agent.hard_guided_pairwise_action_transport import HardGuidedPairwiseActionTransport


class OriginalReferenceHardTransport(HardGuidedPairwiseActionTransport):
    def __init__(self,*args,completion_only=True,original_search_enabled=True,**kwargs):
        super().__init__(*args,**kwargs)
        self._experience_use_guide=False
        self._proposal_guide=''
        self._completion_only=bool(completion_only)
        self._original_search_enabled=bool(original_search_enabled)

    def version(self):
        return '2026.10.11-research-original-reference-hard1-'+('completion' if self._completion_only else 'full')+('-no-search' if not self._original_search_enabled else '')

    def _sampling_target(self):
        return 'original primary and future policy; experience-only full proposal; optional completion-only ordinal selection; no density correction because the objective is greedy Q improvement, not a finite-temperature Gibbs target'

    async def _select_action_response(self,state,chat,prompt,current,pending):
        if not self._original_search_enabled:
            self._event('original_reference_search_disabled',proposal_generated_tokens=0,critic_requests=0)
            return current
        action=self._eligible_action(current)
        if self._completion_only and action is not None and not action[1]:
            self._event('completion_gate_closed',response_tokens=len(current.completion_token_ids),
                proposal_generated_tokens=0,critic_requests=0,
                gate_observes_current_response=True,reason='primary_response_does_not_declare_task_complete')
            return current
        return await super()._select_action_response(state,chat,prompt,current,pending)

    async def _run_agent_loop(self,initial_prompt,chat,original_instruction=''):
        self._proposal_guide,references=self._experience_context.select(original_instruction or initial_prompt)
        self._event('original_reference_experience_proposal_frozen',references=references,
            guide_chars=len(self._proposal_guide),guide_in_primary=False,
            guide_in_future_policy=False,guide_in_proposal=True,
            hidden_reward_used_online=False)
        return await super()._run_agent_loop(initial_prompt,chat,original_instruction)

    async def _generate_action_candidate(self,chat,prompt,seed,current=None):
        model=chat._model
        model.configure_experience(self._proposal_guide,1.,1.)
        try:
            response=await super()._generate_action_candidate(chat,prompt+self._proposal_guide,seed,current)
        finally:
            model.configure_experience('',1.,1.)
        response.extra['reference_density_scope']='native guided proposal score only; not original-policy likelihood'
        return response

    async def _prepare_action_density(self,chat,prompt,current,proposed):
        self._event('original_reference_ordinal_no_density_correction',
            primary='original_policy',proposal='experience_guided_policy',density_requests=0,
            densities_cancel_claim=False,
            justification='Pointwise true-Q greedy improvement permits arbitrary proposals; no stationary Gibbs target claim.')
