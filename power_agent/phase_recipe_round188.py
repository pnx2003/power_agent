"""One reply: general thinking until its natural close, then precise actions."""
from power_agent.code_recipe_sampling_round157 import CodeRecipeAgent, CodeRecipeLLM


class PhaseRecipeLLM(CodeRecipeLLM):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.phase_think_end_id = self.base_tokenizer.token_to_id('</think>')
        self.phase_action_code = True
        self.phase_existing_reply_ids = []
        self.phase_reply_serial = 0
        self.phase_records = []
        self.phase_emit = lambda record: None

    async def _generate_suffix_at_temperature(self, prefix_ids, max_new_tokens, usage, temperature):
        prior = list(getattr(self, 'phase_existing_reply_ids', []))
        cap = min(self.returned_budget.allowance(max_new_tokens),
                  getattr(self, 'max_tokens', 80000)-len(prior))
        self.phase_reply_serial = getattr(self, 'phase_reply_serial', 0)+1
        original_stops = list(self.stop_token_ids)
        phases = ['action'] if self.phase_think_end_id in prior else ['thinking','action']
        generated, target, proposal = [], [], []
        reply_stopped = False
        try:
            for phase in phases:
                if len(generated) >= cap:
                    break
                coding = phase == 'action' and self.phase_action_code
                params = dict(temperature=.6 if coding else 1.,
                              presence_penalty=0. if coding else 1.5)
                self.recipe_parameters = params
                self.stop_token_ids = original_stops+([self.phase_think_end_id] if phase=='thinking' else [])
                record = dict(reply_serial=self.phase_reply_serial, phase=phase,
                    recipe_generation=len(self.recipe_records)+1,
                    prefix_reply_tokens=len(prior)+len(generated), parameters=dict(params),
                    requested_tokens=cap-len(generated))
                ids, base, q, stopped = await super()._generate_suffix_at_temperature(
                    list(prefix_ids)+generated, record['requested_tokens'], usage, params['temperature'])
                generated.extend(ids)
                target.extend(base)
                proposal.extend(q)
                role_stop = any(token in original_stops for token in ids)
                natural_close = bool(ids and ids[-1]==self.phase_think_end_id)
                record.update(returned_tokens=len(ids), natural_thought_close=natural_close,
                              original_role_stop=role_stop)
                self.phase_records.append(record)
                self.phase_emit(record)
                # Stopping on the naturally sampled thought marker only ends
                # the first request. It does not end this assistant reply.
                if phase=='thinking' and natural_close and not role_stop:
                    continue
                reply_stopped = stopped
                break
        finally:
            self.stop_token_ids = original_stops
        self._last_experience_scores = dict(new_target_logprobs=list(target),
            new_memory_logprobs=list(target), new_original_logprobs=None,
            original_score_requested=False, memory_score_source='actual phase-conditioned recipe',
            same_context_rescore_eliminated=True)
        return generated, target, proposal, reply_stopped

    async def continue_action_response(self, **kwargs):
        self.phase_existing_reply_ids = list(kwargs['prefix_token_ids'])
        try:
            response = await super().continue_action_response(**kwargs)
            response.extra['dual_logprobs'].update(proposal_temperature=None,
                temperature_source='per-stage phase_recipe records',
                base_logprob_source='phase_conditioned_recipe_reference')
            return response
        finally:
            self.phase_existing_reply_ids = []


class PhaseRecipeAgent(CodeRecipeAgent):
    LLM_CLASS = PhaseRecipeLLM

    def __init__(self, *args, experiment_arm='phase_recipe', **kwargs):
        if experiment_arm not in ('phase_recipe','split_general_control'):
            raise ValueError(experiment_arm)
        self.phase_recipe_arm = experiment_arm
        super().__init__(*args, experiment_arm='code_recipe', **kwargs)
        self._llm.phase_action_code = experiment_arm=='phase_recipe'

    async def run(self, instruction, environment, context):
        self._llm.phase_emit = lambda record: self._event('phase_recipe_stage', **record)
        try:
            return await super().run(instruction, environment, context)
        finally:
            context.metadata['code_recipe_round157'].update(arm=self.phase_recipe_arm,
                temperature=None,presence_penalty=None,parameters_are_final_state=False,
                parameters_vary_by_natural_phase=True)
            context.metadata['phase_recipe_round188'] = dict(arm=self.phase_recipe_arm,
                stages=self._llm.phase_records,reply_cap=self._llm.max_tokens,
                naturally_sampled_marker=True,discarded_generated_tokens=0,
                alternate_paths=0,critic_calls=0,task_gain_proven=False,
                density='same-forward post-filter densities, concatenated over stages',
                presence_scope='SGLang output-token presence state resets at each request boundary',
                scope='A phase-conditioned policy; not an unrestrictedT1 or whole-trajectory power reference.')

    def version(self):
        return '2026.10.16-round188-'+self.phase_recipe_arm
