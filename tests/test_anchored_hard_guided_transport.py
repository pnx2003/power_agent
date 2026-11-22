import asyncio
from types import SimpleNamespace

from power_agent.anchored_hard_guided_transport import AnchoredHardGuidedTransport


def test_retained_guided_ids_scores_and_only_generated_suffix_cost():
    actor = object.__new__(AnchoredHardGuidedTransport)
    actor._action_domain_limit = 10
    actor._llm = SimpleNamespace(tokenizer=SimpleNamespace(
        encode=lambda *args, **kw: SimpleNamespace(ids=[999])))
    actor._event = lambda *args, **kw: None
    primary = SimpleNamespace(completion_token_ids=[11,999,12,13],
        extra={'target_logprobs': [-.1,-.2,-.3,-.4]})
    async def generate(**kw):
        assert kw['prefix_token_ids'] == [11,999]
        assert kw['prefix_target_logprobs'] == kw['prefix_proposal_logprobs'] == kw['prefix_base_logprobs'] == [-.1,-.2]
        assert kw['max_new_tokens'] == 8 and kw['sampling_temperature'] == 1.
        return SimpleNamespace(completion_token_ids=[11,999,21,22,23],
            extra={'context_budget': {'continuation_prefix_tokens': 2}})
    chat = SimpleNamespace(_model=SimpleNamespace(continue_action_response=generate), messages=[])
    candidate = asyncio.run(actor._generate_action_candidate(chat,'guided prompt',123,primary))
    assert candidate.extra['reference_reasoning_anchor_tokens'] == 2
    assert actor._candidate_output_tokens(candidate) == 3
    assert primary.extra['target_logprobs'] == [-.1,-.2,-.3,-.4]


def test_missing_reasoning_close_uses_full_response_conditional():
    actor = object.__new__(AnchoredHardGuidedTransport)
    actor._llm = SimpleNamespace(tokenizer=SimpleNamespace(
        encode=lambda *args, **kw: SimpleNamespace(ids=[999])))
    assert actor._reasoning_anchor(SimpleNamespace(completion_token_ids=[11,12])) == 0
