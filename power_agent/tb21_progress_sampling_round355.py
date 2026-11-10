"""Execute public-progress controllers using the unchanged official TB harness."""
from power_agent.code_recipe_sampling_round157 import CodeRecipeLLM
from power_agent.progress_sampling_round355 import ProgressController
from power_agent.tb21_registered_sampling_round335 import RegisteredTerminalAgent, RegisteredTerminalLLM


class ProgressSamplingLLM(RegisteredTerminalLLM):
    async def _generate_suffix_at_temperature(self, prefix_ids, max_new_tokens, usage, temperature):
        prior = list(self.phase_existing_reply_ids)
        cap = min(self.returned_budget.allowance(max_new_tokens), self.max_tokens-len(prior))
        self.phase_reply_serial = getattr(self, 'phase_reply_serial', 0) + 1
        role_stops = list(self.stop_token_ids)
        generated, target, proposal = [], [], []
        stopped = False
        split = (self.progress_controller.recipe.always_split or
                 self.progress_controller.recipe.action_mode != 'hot' and bool(self.progress_controller.remaining))
        try:
            while len(generated) < cap:
                current = prior + generated
                thinking = self.phase_think_end_id not in current
                params, phase = self.progress_controller.parameters(thinking)
                self.enable_code_recipe = True
                self.recipe_parameters = dict(params)
                self.stop_token_ids = role_stops + ([self.phase_think_end_id] if split and thinking else [])
                requested = cap-len(generated)
                ids, base, q, stopped = await CodeRecipeLLM._generate_suffix_at_temperature(
                    self, list(prefix_ids)+generated, requested, usage, params['temperature'])
                generated.extend(ids); target.extend(base); proposal.extend(q)
                natural = bool(ids and ids[-1] == self.phase_think_end_id)
                record = dict(reply_serial=self.phase_reply_serial, phase=phase,
                    mode=self.progress_controller.name, recovery=bool(self.progress_controller.remaining),
                    public_state=dict(self.progress_controller.last), parameters=params,
                    prefix_reply_tokens=len(current), requested_tokens=requested,
                    returned_tokens=len(ids), natural_thought_close=natural,
                    original_role_stop=any(t in role_stops for t in ids))
                self.phase_records.append(record); self.phase_emit(record)
                if not ids or any(t in role_stops for t in ids): break
                if split and thinking and natural: continue
                break
        finally:
            self.stop_token_ids = role_stops
        self._last_experience_scores = dict(new_target_logprobs=list(target), new_memory_logprobs=list(target),
            new_original_logprobs=None, original_score_requested=False,
            memory_score_source='actual progress-controlled policy', same_context_rescore_eliminated=True)
        return generated, target, proposal, stopped


class ProgressSamplingAgent(RegisteredTerminalAgent):
    LLM_CLASS = ProgressSamplingLLM

    def __init__(self, *args, registered_policy='error_loop', registered_policy_overrides=None, **kwargs):
        self.progress_recipe = registered_policy
        super().__init__(*args, registered_policy='fixed_explore', **kwargs)
        self._llm.registered_policy_name = registered_policy
        self._llm.progress_controller = ProgressController(registered_policy)
        self.progress_records = []

    async def _advance_turn_in_branch(self, turn, session, pending_completion, **kwargs):
        result = await super()._advance_turn_in_branch(turn, session, pending_completion, **kwargs)
        if (not getattr(self, '_publishing', False) and kwargs.get('record_transition', True)
                and session is self._incumbent_session and not turn.complete):
            record = self._llm.progress_controller.observe(
                self._llm.feedback_recovery, [c.keystrokes for c in turn.commands], turn.terminal_output,
                public_delta=self.hybrid_modes[-1]['public_delta'])
            self.progress_records.append(dict(sample_id=turn.sample_id, **record))
            self._event('progress_sampling_observation', **self.progress_records[-1])
        return result

    async def run(self, instruction, environment, context):
        try:
            return await super().run(instruction, environment, context)
        finally:
            recipe=self._llm.progress_controller.recipe
            context.metadata['progress_sampling_round355'] = dict(recipe=self.progress_recipe,
                observations=self.progress_records,
                base=dict(temperature=recipe.thought_temperature,presence_penalty=recipe.thought_presence,top_p=.95,top_k=20),
                action_base=dict(temperature=recipe.action_temperature,presence_penalty=recipe.action_presence,top_p=.95,top_k=20),
                length_gate_used=False,
                verifier_feedback_used=False, prompts_changed=False, budgets_changed=False,
                extra_candidates=0, reward_gain_proven=False)
            context.metadata.get('registered_sampling_round335',{}).update(thinking_boundary=None,length_gate_used=False)
