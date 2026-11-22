"""Unrestricted native thinking followed by precise or native actions."""
from power_agent.code_recipe_sampling_round157 import CodeRecipeLLM
from power_agent.phase_recipe_round188 import PhaseRecipeAgent, PhaseRecipeLLM


def native_thought_profiles(action_code=True):
    native = dict(temperature=1., presence_penalty=0., top_p=1., top_k=-1)
    return dict(thinking=dict(native), action=(dict(temperature=.6, presence_penalty=0.,
        top_p=.95, top_k=20) if action_code else dict(native)))


class NativeThoughtRecipeLLM(PhaseRecipeLLM):
    async def _generate_suffix_at_temperature(self, prefix_ids, max_new_tokens, usage, temperature):
        prior = list(getattr(self, 'phase_existing_reply_ids', []))
        cap = min(self.returned_budget.allowance(max_new_tokens),
                  getattr(self, 'max_tokens', 80000)-len(prior))
        self.phase_reply_serial = getattr(self, 'phase_reply_serial', 0)+1
        original_stops = list(self.stop_token_ids)
        phases = ['action'] if self.phase_think_end_id in prior else ['thinking', 'action']
        profiles = native_thought_profiles(self.phase_action_code)
        generated, target, proposal = [], [], []
        reply_stopped = False
        try:
            for phase in phases:
                if len(generated)>=cap:
                    break
                params = dict(profiles[phase])
                self.enable_code_recipe = params['top_k']==20
                self.recipe_parameters = dict(temperature=params['temperature'],
                                              presence_penalty=params['presence_penalty'])
                self.stop_token_ids = original_stops+([self.phase_think_end_id] if phase=='thinking' else [])
                record = dict(reply_serial=self.phase_reply_serial, phase=phase,
                    recipe_generation=len(self.recipe_records)+1,
                    prefix_reply_tokens=len(prior)+len(generated), parameters=params,
                    requested_tokens=cap-len(generated))
                ids, base, q, stopped = await CodeRecipeLLM._generate_suffix_at_temperature(
                    self, list(prefix_ids)+generated, record['requested_tokens'], usage, params['temperature'])
                generated.extend(ids)
                target.extend(base)
                proposal.extend(q)
                role_stop = any(i in original_stops for i in ids)
                natural_close = bool(ids and ids[-1]==self.phase_think_end_id)
                record.update(returned_tokens=len(ids), natural_thought_close=natural_close,
                              original_role_stop=role_stop)
                self.phase_records.append(record)
                self.phase_emit(record)
                if phase=='thinking' and natural_close and not role_stop:
                    continue
                reply_stopped = stopped
                break
        finally:
            self.stop_token_ids = original_stops
        self._last_experience_scores = dict(new_target_logprobs=list(target),
            new_memory_logprobs=list(target), new_original_logprobs=None,
            original_score_requested=False, memory_score_source='actual native-thinking/action recipe',
            same_context_rescore_eliminated=True)
        return generated, target, proposal, reply_stopped


class NativeThoughtRecipeAgent(PhaseRecipeAgent):
    LLM_CLASS = NativeThoughtRecipeLLM

    def __init__(self, *args, experiment_arm='native_thought_precise_action', **kwargs):
        if experiment_arm not in ('native_thought_precise_action', 'split_native_control'):
            raise ValueError(experiment_arm)
        self.native_thought_arm = experiment_arm
        super().__init__(*args, experiment_arm=('phase_recipe' if experiment_arm=='native_thought_precise_action'
                                               else 'split_general_control'), **kwargs)

    async def run(self, instruction, environment, context):
        try:
            return await super().run(instruction, environment, context)
        finally:
            context.metadata['code_recipe_round157'].update(arm=self.native_thought_arm, top_p=None, top_k=None)
            context.metadata['phase_recipe_round188'].update(arm=self.native_thought_arm,
                deadline_can_leave_known_unpublished_tail=True)
            context.metadata['native_thought_round197'] = dict(arm=self.native_thought_arm,
                profiles=native_thought_profiles(self._llm.phase_action_code),
                reference='Actual per-stage policy: raw nativeT1 thinking; post-filter precise actions or nativeT1 actions.',
                no_tokens_rejected_for_resampling=True, unknown_tail_usage_remains_unknown=True,
                task_gain_proven=False, whole_trajectory_RL_distribution_claim=False)

    def version(self):
        return '2026.10.17-round197-'+self.native_thought_arm
