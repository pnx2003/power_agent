"""Frozen experience proposal and an explicitly scored token density-ratio target."""

import math

from power_agent.compiled_training_experience import CompiledTrainingExperienceContext
from power_agent.cost_aware_token_power import CostAwareTokenPower
from power_agent.incremental_mcmc_power_smc import DualLogprobProposalLLM
from research.sampling.power_sampling import render_qwen_chat


class ExperienceDualLogprobLLM(DualLogprobProposalLLM):
    supports_experience_target = True
    experience_guide = ''

    def configure_experience(self, guide, alpha, beta):
        if not (alpha >= 1 and 0 <= beta <= alpha):
            raise ValueError('experience target requires alpha>=1 and 0<=beta<=alpha')
        self.experience_guide = guide
        self.target_alpha, self.experience_beta = float(alpha), float(beta)

    def _prepare_unconditioned_prefix(self, prompt, message_history, prefix_ids):
        messages = list(message_history or [])+[dict(role='user', content=prompt)]
        unconditioned = [dict(m, content=str(m.get('content') or '').replace(self.experience_guide, ''))
                         if self.experience_guide else dict(m) for m in messages]
        ids = self.tokenizer.encode(render_qwen_chat(unconditioned), add_special_tokens=False).ids
        ids, _ = self._fit_prompt_ids(ids, context_limit=self.max_input_tokens,
                                     max_new_tokens=self.max_tokens)
        # Append the SAME partial output IDs; do not decode and retokenize them.
        self._unconditioned_prefix_ids = ids+list(prefix_ids)

    async def _generate_suffix_at_temperature(self, prefix_ids, max_new_tokens, usage, temperature):
        temperature_one = math.isclose(temperature, 1., rel_tol=0., abs_tol=1e-12)
        dual_enabled = self.sglang_dual_logprobs
        if temperature_one:
            # q_1 IS the memory-conditioned base policy. Reuse its native
            # decode scores rather than a numerically different prefill pass.
            self.sglang_dual_logprobs = False
        try:
            ids, q, memory_p, stopped = await super()._generate_suffix_at_temperature(
                prefix_ids, max_new_tokens, usage, temperature)
        finally:
            self.sglang_dual_logprobs = dual_enabled
        if temperature_one:
            memory_p = list(q)
        if memory_p is None:
            raise RuntimeError('missing native experience-context T=1 scores')
        alpha, beta = self.target_alpha, self.experience_beta
        original_p = None
        if self.experience_guide and beta < alpha:
            original_p, _ = await self._score_under_base(self._unconditioned_prefix_ids, ids, usage)
            target = [(alpha-beta)*p0+beta*pd for p0, pd in zip(original_p, memory_p, strict=True)]
        else:
            target = [alpha*pd for pd in memory_p]
        self._last_experience_scores = dict(new_target_logprobs=target,
            new_memory_logprobs=memory_p, new_original_logprobs=original_p,
            original_score_requested=original_p is not None,
            memory_score_source='actual_T1_decode_probability' if temperature_one else 'T1_rescore',
            same_context_rescore_eliminated=temperature_one)
        return ids, q, memory_p, stopped

    def _attach_target(self, response, prefix_target):
        scores = self._last_experience_scores
        target = list(prefix_target)+scores['new_target_logprobs']
        if len(target) != len(response.completion_token_ids):
            raise RuntimeError('experience target and output tokens are misaligned')
        response.extra.update(target_logprobs=target, experience_scores=dict(scores,
            new_token_offset=len(prefix_target), alpha=self.target_alpha, beta=self.experience_beta,
            target='(alpha-beta)*log_p_original + beta*log_p_memory',
            base_logprobs_meaning='true_T1_memory_context_policy',
            prefix_scores_reused=True, hidden_reward_used=False))
        response.extra['dual_logprobs']['base_logprob_source'] = scores['memory_score_source']
        return response

    async def continue_action_response(self, *, prefix_target_logprobs=None, **kwargs):
        prefix_ids = kwargs['prefix_token_ids']
        prefix_target = list(prefix_target_logprobs or [])
        if len(prefix_target) != len(prefix_ids):
            raise ValueError('partial response needs aligned experience target scores')
        self._prepare_unconditioned_prefix(kwargs['prompt'], kwargs['message_history'], prefix_ids)
        response = await super().continue_action_response(**kwargs)
        return self._attach_target(response, prefix_target)

    async def call(self, prompt, message_history=None, **kwargs):
        self._prepare_unconditioned_prefix(prompt, message_history, [])
        response = await super().call(prompt, message_history, **kwargs)
        return self._attach_target(response, [])


class ExperienceTokenPower(CostAwareTokenPower):
    LLM_CLASS = ExperienceDualLogprobLLM

    def __init__(self, *args, experience_index_path, experience_beta=1.5,
                 experience_max_chars=5000, experience_use_guide=True, **kwargs):
        self._experience_beta = float(experience_beta)
        self._experience_use_guide = bool(experience_use_guide)
        self._experience_context = CompiledTrainingExperienceContext(
            experience_index_path, max_chars=experience_max_chars)
        super().__init__(*args, **kwargs)
        self._llm.configure_experience('', self._fixed_alpha, self._experience_beta)

    @classmethod
    def name(cls):
        return 'experience-density-ratio-token-power-mh'

    def version(self):
        return '2026.10.05.3-v77'

    def _sampling_target(self):
        return 'p_original^(alpha-beta)*p_frozen_training_memory^beta'

    def _event(self, event, **values):
        if event == 'exact_token_proposal':
            values.update(current_target=self._fixed_alpha*values['current_base'],
                proposed_target=self._fixed_alpha*values['proposed_base'],
                target_log_ratio=self._fixed_alpha*(values['proposed_base']-values['current_base']),
                proposal_log_ratio=values['current_proposal']-values['proposed_proposal'],
                base_score_fields_meaning='target_log_potential_divided_by_alpha')
        return super()._event(event, **values)

    def _exact_scores(self, state):
        target = math.fsum(v for turn in state.turns
                          for v in turn.response.extra['target_logprobs'])
        proposal = math.fsum(v for turn in state.turns for v in turn.proposal_logprobs)
        if state.partial is not None:
            if state.partial.target_logprobs is None:
                raise RuntimeError('partial experience target scores were lost')
            target += math.fsum(state.partial.target_logprobs)
            proposal += math.fsum(state.partial.proposal_logprobs)
        # The inherited kernel multiplies its first score by fixed_alpha.
        # These are log potentials / alpha, NOT normalized base probabilities.
        return target/self._fixed_alpha, proposal

    async def _run_agent_loop(self, initial_prompt, chat, original_instruction=''):
        guide, references = self._experience_context.select(original_instruction)
        if not self._experience_use_guide:
            guide, references = '', []
        self._experience_selection = references
        self._llm.configure_experience(guide, self._fixed_alpha, self._experience_beta)
        self._event('training_experience_target_frozen', references=references,
                    guide_chars=len(guide), alpha=self._fixed_alpha, beta=self._experience_beta,
                    target=self._sampling_target(), proposal_context='fixed_training_experience',
                    updated_inside_chain=False, benchmark_information='instruction_only',
                    per_step_reward_judge=False, hidden_reward_used_online=False)
        return await super()._run_agent_loop(initial_prompt+guide, chat, original_instruction)

    async def run(self, instruction, environment, context):
        try:
            return await super().run(instruction, environment, context)
        finally:
            details = (context.metadata or {}).get('cumulative_mcmc_power', {})
            details.update(experiment_arm='v77_compiled_training_experience_token_mh',
                experience_beta=self._experience_beta,
                reference_selection=getattr(self, '_experience_selection', []),
                target=self._sampling_target(), target_scores='separate_explicit_token_log_potentials',
                proposal_correction='actual_memory_context_q_T', pretrained_parameters_changed=False,
                exact_global_sample_claim=False, equivalent_to_true_reward_rl_claim=False)
