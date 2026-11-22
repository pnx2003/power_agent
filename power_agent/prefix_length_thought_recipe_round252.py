"""Precise short thought, unrestricted long thought, precise natural actions."""
import math
from power_agent.code_recipe_sampling_round157 import CodeRecipeAgent, CodeRecipeLLM
from power_agent.phase_recipe_round188 import PhaseRecipeLLM

THINKING_BOUNDARY = 8192


class PrefixLengthThoughtLLM(PhaseRecipeLLM):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.relax_long_thought = True

    async def _generate_suffix_at_temperature(self, prefix_ids, max_new_tokens, usage, temperature):
        if not math.isclose(temperature, .6):
            raise ValueError('Each reply starts from the Code reference')
        prior = list(self.phase_existing_reply_ids)
        cap = min(self.returned_budget.allowance(max_new_tokens), self.max_tokens-len(prior))
        self.phase_reply_serial = getattr(self, 'phase_reply_serial', 0)+1
        role_stops = list(self.stop_token_ids)
        generated, target, proposal = [], [], []
        reply_stopped = False
        try:
            while len(generated) < cap:
                current = prior+generated
                thinking = self.phase_think_end_id not in current
                short = thinking and len(current) < THINKING_BOUNDARY
                native = thinking and not short and self.relax_long_thought
                stage = 'short_thought' if short else 'long_thought' if thinking else 'action'
                requested = cap-len(generated)
                if short:
                    requested = min(requested, THINKING_BOUNDARY-len(current))
                params = dict(temperature=1. if native else .6, presence_penalty=0.,
                              top_p=1. if native else .95, top_k=-1 if native else 20)
                self.enable_code_recipe = not native
                self.recipe_parameters = {k:params[k] for k in ['temperature','presence_penalty']}
                self.stop_token_ids = role_stops+([self.phase_think_end_id] if thinking else [])
                record = dict(reply_serial=self.phase_reply_serial,phase=stage,
                    recipe_generation=len(self.recipe_records)+1,
                    prefix_reply_tokens=len(current),parameters=params,
                    requested_tokens=requested,relaxation_enabled=self.relax_long_thought)
                ids, base, q, stopped = await CodeRecipeLLM._generate_suffix_at_temperature(
                    self,list(prefix_ids)+generated,requested,usage,params['temperature'])
                generated.extend(ids)
                target.extend(base)
                proposal.extend(q)
                role_stop = any(token in role_stops for token in ids)
                natural_close = bool(ids and ids[-1]==self.phase_think_end_id)
                record.update(returned_tokens=len(ids),natural_thought_close=natural_close,
                              original_role_stop=role_stop)
                self.phase_records.append(record)
                self.phase_emit(record)
                if role_stop:
                    reply_stopped = stopped
                    break
                if thinking and natural_close:
                    continue
                if short and not stopped and len(ids)==requested:
                    continue
                reply_stopped = stopped
                break
        finally:
            self.stop_token_ids = role_stops
        self._last_experience_scores = dict(new_target_logprobs=list(target),
            new_memory_logprobs=list(target),new_original_logprobs=None,
            original_score_requested=False,memory_score_source='actual length-conditioned recipe',
            same_context_rescore_eliminated=True)
        return generated,target,proposal,reply_stopped

    async def continue_action_response(self, **kwargs):
        response = await super().continue_action_response(**kwargs)
        response.extra['dual_logprobs']['base_logprob_source'] = 'length_conditioned_recipe_reference'
        return response


class PrefixLengthThoughtAgent(CodeRecipeAgent):
    LLM_CLASS = PrefixLengthThoughtLLM

    def __init__(self,*args,experiment_arm='length_thought_native',**kwargs):
        if experiment_arm not in ['length_thought_native','split_length_code_control']:
            raise ValueError(experiment_arm)
        self.length_thought_arm = experiment_arm
        super().__init__(*args,experiment_arm='code_recipe',**kwargs)
        self._llm.relax_long_thought = experiment_arm=='length_thought_native'

    async def run(self,instruction,environment,context):
        self._llm.phase_emit = lambda record:self._event('length_thought_recipe_stage',**record)
        try:
            return await super().run(instruction,environment,context)
        finally:
            context.metadata['code_recipe_round157'].update(arm=self.length_thought_arm,
                temperature=None,top_p=None,top_k=None,presence_penalty=0.,
                parameters_are_final_state=False,parameters_vary_by_prefix=True)
            context.metadata['length_thought_round252'] = dict(arm=self.length_thought_arm,
                thinking_boundary=THINKING_BOUNDARY,stages=self._llm.phase_records,
                natural_thinking_close_only=True,forced_boundary_tokens=0,
                extra_student_continuations=0,critic_calls=0,
                reference='Actual Code/Native per-stage policy, all tokens preserved and charged.',
                task_gain_proven=False,whole_trajectory_RL_distribution_claim=False)

    def version(self):
        return '2026.10.17-round252-'+self.length_thought_arm
