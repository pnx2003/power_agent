"""Frozen experience proposal, bounded public-value target, actual-q MH correction.

Fixed-horizon ideal target: P_memory(path) exp(lambda * value(public prefix)).
The public critic is a surrogate, not the hidden benchmark reward. Finite steps,
growing horizons, restore assumptions and time censorship still limit exactness.
"""
import json
import math
import time

from harbor.llms.base import LLMResponse
from harbor.models.metric import UsageInfo
from power_agent.practical_experience_mh import PracticalExperienceMH


def normalized_success_score(log_success, log_failure):
    delta = log_failure - log_success
    if delta >= 0:
        e = math.exp(-delta)
        return e / (1 + e)
    return 1 / (1 + math.exp(delta))


def value_prompt(task, guide, turns, partial_text=''):
    """A fixed measurable function of public task, experience and history only."""
    observations = []
    for turn in turns[-5:]:
        observations.append(dict(
            commands=[c.keystrokes for c in turn.commands if c.keystrokes.strip()],
            observation=turn.terminal_output[-3000:],
            completed=turn.complete))
    payload = dict(task=task, frozen_training_experience=guide,
                   recent_public_interactions=observations,
                   partial_next_response=partial_text[-2000:])
    return ('<|im_start|>system\nEstimate whether the current agent can finish the '
        'original task if it continues from this state. Use the task requirements '
        'and observed tool results. A plan or an assertion of completion is not '
        'evidence that artifacts meet requirements. Account for errors, unfinished '
        'work, and verified progress. Choose A for likely success, B for likely '
        'failure. Output only A or B.\n<|im_end|>\n<|im_start|>user\n'
        +json.dumps(payload,ensure_ascii=False)+'\n<|im_end|>\n'
        '<|im_start|>assistant\n<think>\n</think>\n\n')


class ValueGuidedExperienceMH(PracticalExperienceMH):
    def __init__(self, *args, public_value_lambda=4., public_value_enabled=True,
                 public_value_score_backend='prefill_choices', **kwargs):
        self._public_value_lambda=float(public_value_lambda)
        self._public_value_enabled=bool(public_value_enabled)
        self._public_value_score_backend=public_value_score_backend
        if public_value_score_backend not in ('prefill_choices','next_token_ids'):
            raise ValueError('unknown public value score backend')
        if not math.isfinite(self._public_value_lambda) or self._public_value_lambda<0:
            raise ValueError('public value lambda must be finite and nonnegative')
        super().__init__(*args, **kwargs)
        # Preserve the exact response scoring machinery, remove likelihood sharpening.
        self._fixed_alpha=self._experience_beta=1.
        self._llm.configure_experience('',1.,1.)
        self._public_values={}
        self._critic_requests=0
        self._critic_prompt_tokens=self._critic_completion_tokens=0
        self._critic_wall_seconds=0.

    @classmethod
    def name(cls):
        return 'experience-public-value-mh'

    def version(self):
        return '2026.10.11-research-value-mh2' if self._public_value_score_backend=='next_token_ids' else '2026.10.11-research-value-mh1'

    def _sampling_target(self):
        return 'p_frozen_training_memory * exp(lambda * fixed_public_critic)' if self._public_value_enabled else 'p_frozen_training_memory'

    def _value_prompt(self,state):
        partial=self._llm.tokenizer.decode(state.partial.token_ids,skip_special_tokens=False) if state.partial is not None else ''
        return value_prompt(self._task_instruction,self._llm.experience_guide,state.turns,partial)

    async def _prepare_exact_comparison(self,current,proposed):
        if not self._public_value_enabled:
            return
        prompts=list(dict.fromkeys(self._value_prompt(s) for s in (current,proposed)))
        prompts=[p for p in prompts if p not in self._public_values]
        if not prompts:
            return
        self._require_sampling_budget('before_public_value_comparison')
        tok=self._llm.tokenizer
        choices=[tok.encode(c,add_special_tokens=False).ids for c in 'AB']
        assert all(len(c)==1 for c in choices)
        prefix_ids=[tok.encode(p,add_special_tokens=False).ids for p in prompts]
        if self._public_value_score_backend=='next_token_ids':
            input_ids=prefix_ids
            request=dict(input_ids=input_ids,logprob_start_len=-1,
                         token_ids_logprob=[c[0] for c in choices])
        else:
            input_ids=[prefix+c for prefix in prefix_ids for c in choices]
            starts=[len(prefix)-1 for prefix in prefix_ids for _ in choices]
            request=dict(input_ids=input_ids,logprob_start_len=starts)
        self.returned_budget.allowance(len(input_ids))
        started=time.monotonic()
        try:
            response=await self._llm._client.post(
                self._llm.api_base.rstrip('/').removesuffix('/v1')+'/generate',
                timeout=min(120,max(.1,self._sampling_deadline-time.monotonic())),
                json=dict(request,sampling_params=dict(max_new_tokens=1,
                    temperature=1.,top_p=1.,top_k=-1,sampling_seed=20261011),
                    return_logprob=True))
        finally:
            elapsed=time.monotonic()-started
            self._critic_wall_seconds+=elapsed
            self._proposal_spent_sec+=elapsed
        response.raise_for_status(); rows=response.json()
        self._critic_requests+=1
        for i,prompt in enumerate(prompts):
            if self._public_value_score_backend=='next_token_ids':
                pair=[rows[i]]
                entries=rows[i]['meta_info']['output_token_ids_logprobs'][0]
                assert [e[1] for e in entries]==[c[0] for c in choices]
                scores=[e[0] for e in entries]
            else:
                pair=rows[2*i:2*i+2]
                scores=[]
                for j,row in enumerate(pair):
                    prefill=row['meta_info']['input_token_logprobs']
                    assert prefill[-1][1]==choices[j][0]
                    scores.append(prefill[-1][0])
            value=normalized_success_score(*scores);self._public_values[prompt]=value
            prompt_tokens=sum(row['meta_info']['prompt_tokens'] for row in pair)
            completion_tokens=sum(row['meta_info']['completion_tokens'] for row in pair)
            cached_tokens=sum(row['meta_info'].get('cached_tokens',0) for row in pair)
            self.returned_budget.charge(completion_tokens)
            self._critic_prompt_tokens+=prompt_tokens;self._critic_completion_tokens+=completion_tokens
            self._aux_responses.append(LLMResponse(content=json.dumps(dict(public_value=value)),
                model_name=self._llm.model_name,usage=UsageInfo(prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,cache_tokens=cached_tokens,cost_usd=0.)))
            self._event('public_value_scored',value=value,log_choice_probabilities=scores,
                prompt_tokens=prompt_tokens,completion_tokens=completion_tokens,
                hidden_reward_used=False,critic='fixed_native_A_B_probability',
                score_backend=self._public_value_score_backend)

    def _exact_scores(self,state):
        base,proposal=super()._exact_scores(state)
        if not self._public_value_enabled:
            return base,proposal
        value=self._public_values[self._value_prompt(state)]
        return base+self._public_value_lambda*value,proposal

    async def run(self,instruction,environment,context):
        self._event('research_public_value_configuration',enabled=self._public_value_enabled,
                    score_backend=self._public_value_score_backend,
                    reward_lambda=self._public_value_lambda,likelihood_exponent=1.,
                    hidden_verifier_used_online=False)
        try:
            return await super().run(instruction,environment,context)
        finally:
            context.metadata['research_public_value_mh']=dict(
                enabled=self._public_value_enabled,reward_lambda=self._public_value_lambda,
                likelihood_exponent=1.,target=self._sampling_target(),critic_requests=self._critic_requests,
                critic_prompt_tokens=self._critic_prompt_tokens,critic_completion_tokens=self._critic_completion_tokens,
                critic_wall_seconds=self._critic_wall_seconds,score_backend=self._public_value_score_backend,
                hidden_verifier_used_online=False,exact_global_sample_claim=False,
                true_reward_rl_equivalence_claim=False)
