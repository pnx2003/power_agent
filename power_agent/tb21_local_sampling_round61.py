"""Matched TB2.1 controls and bounded MH on one native stopping prefix."""
from dataclasses import replace
import math
import random

from harbor.models.metric import UsageInfo
from power_agent.action_prefill_reference_agent import ActionPrefillLLM
from power_agent.diagnostic_experience_power import DiagnosticExperiencePower


ARMS = ('base', 'direct', 'memory', 'prefill', 'mh128', 'mh512', 'conditional')


def prefix_log_accept(primary, proposal, alpha):
    """Independent q proposals, target q(prefix)^alpha; stop is absorbing."""
    return min(0.0, (alpha - 1.0) * (math.fsum(proposal) - math.fsum(primary)))


class LocalPrefixLLM(ActionPrefillLLM):
    def __init__(self, *args, local_prefix_tokens=0, local_alpha=1.0,
                 local_selection_seed=0, **kwargs):
        super().__init__(*args, **kwargs)
        self.local_prefix_tokens = int(local_prefix_tokens)
        self.local_alpha = float(local_alpha)
        self.local_rng = random.Random(local_selection_seed)
        self.local_generations = 0
        self.local_records = []

    async def continue_action_response(self, **kwargs):
        native = super().continue_action_response
        if not kwargs['prefix_token_ids']:
            self.local_generations += 1
        width = self.local_prefix_tokens
        remaining = self.returned_budget.limit - self.returned_budget.used
        enabled = (width > 0 and not kwargs['prefix_token_ids']
                   and self.local_generations in (3, 8)
                   and kwargs['max_new_tokens'] >= width
                   and remaining >= 2 * width + 2048)
        if not enabled:
            return await native(**kwargs)
        # Eligibility is fixed before either draw, independent of their scores.
        short = dict(kwargs, max_new_tokens=width)
        primary = await native(**short)
        proposed = await native(**dict(short, seed=(kwargs['seed'] + 104729) % (2**31 - 1)))
        old_q = primary.extra['dual_logprobs']['proposal_logprobs']
        new_q = proposed.extra['dual_logprobs']['proposal_logprobs']
        if not (len(old_q) == len(primary.completion_token_ids)
                and len(new_q) == len(proposed.completion_token_ids)):
            raise RuntimeError('Native stopping-prefix scores are not aligned')
        log_accept = prefix_log_accept(old_q, new_q, self.local_alpha)
        log_uniform = math.log(max(self.local_rng.random(), 1e-300))
        accepted = log_uniform < log_accept
        selected = proposed if accepted else primary
        record = dict(generation=self.local_generations, width=width,
                      alpha=self.local_alpha, primary_ids=primary.completion_token_ids,
                      proposal_ids=proposed.completion_token_ids,
                      primary_log_q=math.fsum(old_q), proposal_log_q=math.fsum(new_q),
                      log_accept=log_accept, log_uniform=log_uniform, accepted=accepted,
                      target='q_T1(native stopping prefix)^alpha',
                      candidate_tools_executed=0, finite_update_not_exact_sample=True)
        self.local_records.append(record)
        responses = [primary, proposed]
        if selected.extra['finish_reason'] != 'stop':
            dual = selected.extra['dual_logprobs']
            tail = dict(kwargs, prefix_token_ids=list(selected.completion_token_ids),
                        prefix_proposal_logprobs=list(dual['proposal_logprobs']),
                        prefix_base_logprobs=list(dual['base_logprobs']),
                        prefix_target_logprobs=list(selected.extra['target_logprobs']),
                        max_new_tokens=kwargs['max_new_tokens'] - len(selected.completion_token_ids))
            if tail['max_new_tokens'] > 0:
                selected = await native(**tail)
                responses.append(selected)
        # Native IDs describe only the retained prefix/tail. Usage includes BOTH
        # draws, including rejected tokens, so the actor ledger charges all work.
        usage = UsageInfo(prompt_tokens=sum(r.usage.prompt_tokens for r in responses),
                          completion_tokens=sum(r.usage.completion_tokens for r in responses),
                          cache_tokens=sum(r.usage.cache_tokens or 0 for r in responses),
                          cost_usd=0.0)
        return replace(selected, usage=usage,
                       extra=dict(selected.extra, local_prefix_mh=record))


class TB21LocalSamplingAgent(DiagnosticExperiencePower):
    LLM_CLASS = LocalPrefixLLM

    def __init__(self, *args, experiment_arm='base', **kwargs):
        if experiment_arm not in ARMS:
            raise ValueError('Unknown registered TB2.1 arm')
        self.experiment_arm = experiment_arm
        width, alpha = {'mh128': (128, 1.5), 'mh512': (512, 1.1)}.get(experiment_arm, (0, 1.0))
        seed = int(kwargs.get('sampling_seed', 0))
        kwargs.update(diagnostic_arm=('base' if experiment_arm in ('base', 'direct') else
                                      'feedback' if experiment_arm == 'conditional' else 'guide'),
                      fixed_alpha=1.0, experience_beta=1.0, public_review_limit=0,
                      proposal_temperature=1.0, incumbent_temperature=1.0)
        kwargs['llm_kwargs'] = dict(kwargs.get('llm_kwargs') or {},
            direct_action_mode=experiment_arm != 'base', action_prefill_mode=experiment_arm == 'prefill',
            local_prefix_tokens=width, local_alpha=alpha, local_selection_seed=seed + 61000)
        super().__init__(*args, **kwargs)
        self._llm.sampling_compute = {}

    @classmethod
    def name(cls):
        return 'tb21-local-sampling-round61'

    def version(self):
        return '2026.10.13-round61-native-stopping-prefix'

    async def _advance_turn_in_branch(self, turn, session, pending_completion, **kwargs):
        # Preserve original transition execution, with a plain byte/text loop
        # key and no extra reviewer. All arms use the same repeated-action stop.
        result = await super(DiagnosticExperiencePower, self)._advance_turn_in_branch(
            turn, session, pending_completion, **kwargs)
        if (kwargs.get('record_transition', True) and session is self._incumbent_session
                and not turn.timeout_occurred and not turn.complete):
            commands = tuple(c.keystrokes for c in turn.commands if c.keystrokes.strip())
            if commands:
                key = (commands, turn.terminal_output)
                self._loop_counts[key] += 1
                if self._loop_counts[key] >= self.repeated_action_limit:
                    self._loop_stop = True
        return result

    async def run(self, instruction, environment, context):
        try:
            return await super().run(instruction, environment, context)
        finally:
            context.metadata['tb21_round61'] = dict(arm=self.experiment_arm,
                local_prefix_records=self._llm.local_records,
                all_generation_charged=self.returned_budget.used,
                local_target_not_whole_trajectory_power=True,
                hidden_verifier_used_online=False, Fable_calls=0)
