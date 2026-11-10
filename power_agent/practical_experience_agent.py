"""Bounded live-state experience with action accounting and public completion review."""

from power_agent.diagnostic_experience_power import DiagnosticExperiencePower, TotalDecodeExhausted
from power_agent.experience_sampling_ablation import SamplingComputeLLM


WORK_PROTOCOL = '''

Execution budget protocol:
- Keep analysis short and return complete action JSON. Prefer a small executable
  step over a long repeated discussion. Write long implementations in manageable
  file edits, then inspect actual errors and exit status.
- Inventory every explicit deliverable, version, required feature, output format
  and performance constraint in the original task. A suggested sanity check may
  cover only part of that contract.
- Poll running work without sending input or restarting it. While a download or
  build progresses, preserve it. If it stalls, inspect measurable progress and
  the error before changing approach.
- Test on disposable copies when a test mutates source fixtures, unless the task
  explicitly requests changing the originals. Verify public requirements against
  actual outputs; a completion claim alone does not establish correctness.
'''


def action_counts(turns):
    actions = sum(any(c.keystrokes.strip() for c in t.commands) for t in turns)
    polls = sum(bool(t.commands) and all(not c.keystrokes.strip() for c in t.commands) for t in turns)
    return actions, polls


class PracticalExperienceAgent(DiagnosticExperiencePower):
    LLM_CLASS = SamplingComputeLLM

    def __init__(self, *args, adaptive_experience=True, meaningful_action_limit=128,
                 finish_warning_tokens=8192, **kwargs):
        self._adaptive_experience = bool(adaptive_experience)
        self._meaningful_action_limit = int(meaningful_action_limit)
        self._finish_warning_tokens = int(finish_warning_tokens)
        if self._meaningful_action_limit < 1 or self._finish_warning_tokens < 1:
            raise ValueError('action limit and finishing warning must be positive')
        kwargs.update(diagnostic_arm='feedback', fixed_alpha=1., experience_beta=1.,
                      proposal_temperature=1., incumbent_temperature=1.,
                      max_turns=1000000, public_review_limit=1)
        super().__init__(*args, **kwargs)
        self._llm.sampling_compute = {}
        self._turn_prompt_key = None
        self._turn_prompt_text = None

    def version(self):
        return '2026.10.09-v81'

    def _sampling_target(self):
        return 'single_live_policy_with_optional_conditional_training_lessons_and_public_review'

    def _require_sampling_budget(self, boundary):
        super()._require_sampling_budget(boundary)
        turns = getattr(getattr(self, '_retained', None), 'turns', [])
        actions, _ = action_counts(turns)
        confirming = bool(turns and getattr(turns[-1], 'pending_completion_after', False))
        if actions >= self._meaningful_action_limit and not confirming:
            raise TotalDecodeExhausted('meaningful_action_limit')

    def _with_live_experience(self, prompt, turns, *, log_event):
        # One action can span several native continuation requests. Freeze its
        # complete prompt until the action ends, including budget/lesson text.
        # There are no MH revisits, so only the current prefix needs caching.
        key = tuple(t.sample_id for t in turns)
        if self._turn_prompt_key == key:
            return self._turn_prompt_text
        if self._adaptive_experience:
            prompt = super()._with_live_experience(prompt, turns, log_event=log_event)
        remaining = self.returned_budget.limit-self.returned_budget.used
        actions, polls = action_counts(turns)
        prompt += (f'\n\nRemaining total output budget: {remaining} tokens. '
                   f'Executed actions: {actions}; pure polls: {polls}. '
                   'Pure polls do not consume the action allowance, but do consume time and tokens. '
                   'Keep the next response concise and executable.')
        if remaining <= self._finish_warning_tokens:
            prompt += ('\nBudget is now limited: prioritize completing and saving required outputs, '
                       'checking explicit requirements, and fixing observed failures. '
                       'Avoid restarting working builds or replacing a mostly working solution. '
                       'Submit only when the actual deliverables satisfy the original task.')
            if log_event:
                self._event('finishing_budget_warning', remaining_tokens=remaining,
                            action_count=actions, poll_count=polls,
                            enforcement='prompt_guidance_with_unchanged_hard_total_cap')
        self._turn_prompt_key, self._turn_prompt_text = key, prompt
        return prompt

    async def _run_agent_loop(self, initial_prompt, chat, original_instruction=''):
        original_instruction = original_instruction or initial_prompt
        return await super()._run_agent_loop(initial_prompt+WORK_PROTOCOL, chat, original_instruction)

    async def run(self, instruction, environment, context):
        self._event('practical_experience_configuration',
                    adaptive_experience=self._adaptive_experience,
                    meaningful_action_limit=self._meaningful_action_limit,
                    finish_warning_tokens=self._finish_warning_tokens,
                    total_token_limit=self.returned_budget.limit,
                    effective_mcmc_steps=self._mcmc_steps,
                    public_review_limit=self.public_review_limit,
                    initial_static_guide=False, hidden_verifier_used_online=False)
        try:
            return await super().run(instruction, environment, context)
        finally:
            turns = getattr(getattr(self, '_retained', None), 'turns', [])
            actions, polls = action_counts(turns)
            details = dict(adaptive_experience=self._adaptive_experience,
                           actions=actions, polls=polls,
                           total_token_limit=self.returned_budget.limit,
                           returned_tokens=self.returned_budget.used,
                           public_reviews=self._public_reviews,
                           sampling_compute=dict(self._llm.sampling_compute))
            context.metadata['v81_practical_experience'] = details
            self._event('practical_experience_summary', **details)
