"""Score the same canonical pair with sequential, individually charged echoes."""
import json
import time

from harbor.llms.base import LLMResponse
from harbor.models.metric import UsageInfo
from power_agent.pairwise_action_transport import PairwiseActionTransport
from power_agent.value_guided_experience_mh import normalized_success_score


class SequentialPairwiseActionTransport(PairwiseActionTransport):
    def version(self):
        return '2026.10.11-research-pairwise-sequential-echo1'

    async def _prepare_exact_comparison(self, current, proposed):
        if not self._public_value_enabled:
            return
        prompts = list(dict.fromkeys(self._value_prompt(s) for s in (current, proposed)))
        prompts = [p for p in prompts if p not in self._public_values]
        if not prompts:
            return
        self._require_sampling_budget('before_public_value_comparison')
        tok = self._llm.tokenizer
        choices = [tok.encode(c, add_special_tokens=False).ids for c in 'AB']
        assert all(len(c) == 1 for c in choices)
        self.returned_budget.allowance(2*len(prompts))
        for prompt in prompts:
            prefix = tok.encode(prompt, add_special_tokens=False).ids
            scores = []
            totals = dict(prompt_tokens=0, completion_tokens=0, cached_tokens=0)
            for choice, ids in zip('AB', choices):
                started = time.monotonic()
                self._critic_requests += 1
                try:
                    response = await self._llm._client.post(
                        self._llm.api_base.rstrip('/').removesuffix('/v1')+'/generate',
                        timeout=min(120, max(.1, self._sampling_deadline-time.monotonic())),
                        json=dict(input_ids=[prefix+ids], logprob_start_len=[len(prefix)-1],
                            sampling_params=dict(max_new_tokens=1, temperature=1.,
                                top_p=1., top_k=-1, sampling_seed=20261011),
                            return_logprob=True))
                finally:
                    elapsed = time.monotonic()-started
                    self._critic_wall_seconds += elapsed
                    self._proposal_spent_sec += elapsed
                response.raise_for_status()
                row = response.json()[0]
                meta = row['meta_info']
                usage = dict(prompt_tokens=meta['prompt_tokens'],
                    completion_tokens=meta['completion_tokens'],
                    cache_tokens=meta.get('cached_tokens', 0), cost_usd=0.)
                # Charge each returned row before the next RPC, including when
                # a subsequent echo fails or this row has malformed logprobs.
                self.returned_budget.charge(usage['completion_tokens'])
                self._critic_prompt_tokens += usage['prompt_tokens']
                self._critic_completion_tokens += usage['completion_tokens']
                self._aux_responses.append(LLMResponse(
                    content=json.dumps(dict(pair_preference_echo=choice)),
                    model_name=self._llm.model_name, usage=UsageInfo(**usage)))
                for key in totals:
                    totals[key] += meta.get(key, 0)
                self._event('public_value_echo_returned', choice=choice,
                    prompt_tokens=usage['prompt_tokens'],
                    completion_tokens=usage['completion_tokens'],
                    cached_tokens=usage['cache_tokens'], transport='sequential_input_echo')
                prefill = meta['input_token_logprobs']
                assert prefill[-1][1] == ids[0]
                scores.append(prefill[-1][0])
            value = normalized_success_score(*scores)
            self._public_values[prompt] = value
            self._event('public_value_scored', value=value, log_choice_probabilities=scores,
                **totals, hidden_reward_used=False, critic='fixed_native_A_B_probability',
                score_backend='prefill_choices', echo_transport='sequential_input_echo')
