"""Frozen registered policies on the existing TerminalBench native harness."""
import random

from power_agent.hybrid_length_feedback_round295 import HybridLengthFeedbackAgent, HybridSamplingLLM
from power_agent.code_recipe_sampling_round157 import CodeRecipeLLM
from power_agent.research_sampling_round326 import policy_for, recovery_for, stage_plan


class RegisteredTerminalLLM(HybridSamplingLLM):
    async def _post_generate(self, payload):
        self.registered_request_ordinal += 1
        payload = dict(payload, sampling_params=dict(payload['sampling_params'],
            sampling_seed=(self.registered_seed*1000003+self.registered_request_ordinal) % 2147483647))
        return await super()._post_generate(payload)

    async def _generate_suffix_at_temperature(self, prefix_ids, max_new_tokens, usage, temperature):
        prior = list(self.phase_existing_reply_ids)
        cap = min(self.returned_budget.allowance(max_new_tokens), self.max_tokens-len(prior))
        self.phase_reply_serial = getattr(self, 'phase_reply_serial', 0)+1
        draw = random.Random(self.registered_seed*1000003+self.phase_reply_serial+719).random()
        recovery = recovery_for(self.registered_policy, self.feedback_recovery, draw)
        role_stops = list(self.stop_token_ids)
        generated, target, proposal = [], [], []
        stopped = False
        try:
            while len(generated) < cap:
                current = prior+generated
                thinking = self.phase_think_end_id not in current
                params, phase, requested, stop_thinking = stage_plan(
                    self.registered_policy, recovery, thinking, len(current), cap-len(generated))
                self.enable_code_recipe = params['top_k']>0 or params['top_p']<1.
                self.recipe_parameters = dict(temperature=params['temperature'],presence_penalty=params['presence_penalty'],
                    top_p=params['top_p'],top_k=params['top_k'])
                # Whole-reply recovery is a single draw across the natural thought end.
                stop_thinking = stop_thinking and not (recovery and self.registered_policy.action_recovery)
                self.stop_token_ids = role_stops+([self.phase_think_end_id] if stop_thinking else [])
                ids, base, q, stopped = await CodeRecipeLLM._generate_suffix_at_temperature(
                    self,list(prefix_ids)+generated,requested,usage,params['temperature'])
                generated.extend(ids); target.extend(base); proposal.extend(q)
                natural = bool(ids and ids[-1]==self.phase_think_end_id)
                record = dict(reply_serial=self.phase_reply_serial,phase=phase,mode=self.registered_policy_name,
                    recovery=recovery,public_error=bool(self.feedback_recovery),random_draw=draw,
                    prefix_reply_tokens=len(current),parameters=params,requested_tokens=requested,
                    returned_tokens=len(ids),natural_thought_close=natural,
                    original_role_stop=any(t in role_stops for t in ids))
                self.phase_records.append(record); self.phase_emit(record)
                if not ids or any(t in role_stops for t in ids): break
                if stop_thinking and natural: continue
                if phase=='short_thought' and not stopped and len(ids)==requested: continue
                break
        finally:
            self.stop_token_ids=role_stops
        self._last_experience_scores=dict(new_target_logprobs=list(target),new_memory_logprobs=list(target),
            new_original_logprobs=None,original_score_requested=False,
            memory_score_source='actual registered TerminalBench policy',same_context_rescore_eliminated=True)
        return generated,target,proposal,stopped


class RegisteredTerminalAgent(HybridLengthFeedbackAgent):
    LLM_CLASS=RegisteredTerminalLLM

    def __init__(self,*args,registered_policy='method',registered_policy_overrides=None,**kwargs):
        seed=int(kwargs.get('sampling_seed',0))
        super().__init__(*args,experiment_arm='hybrid_thought05',**kwargs)
        self._llm.registered_policy_name=registered_policy
        self._llm.registered_policy=policy_for(registered_policy, registered_policy_overrides)
        self._llm.registered_policy_overrides=registered_policy_overrides or {}
        self._llm.registered_seed=seed
        self._llm.registered_request_ordinal=0

    async def run(self,instruction,environment,context):
        try:
            return await super().run(instruction,environment,context)
        finally:
            context.metadata['registered_sampling_round335']=dict(policy=self._llm.registered_policy_name,
                policy_overrides=self._llm.registered_policy_overrides,
                thinking_boundary=self._llm.registered_policy.length_boundary,
                seed=self._llm.registered_seed,per_request_native_seed=True,
                phases=self._llm.phase_records,random_rate_matched_in_expectation=True,
                historical_scores_reused=False,server_deterministic_inference=False)
            context.metadata.get('code_recipe_round157',{}).update(
                sampling_seed=self._llm.registered_seed,parameters_are_final_state=False)
