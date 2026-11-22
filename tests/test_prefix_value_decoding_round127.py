import math

import pytest

from power_agent.prefix_value_decoding_round127 import success_probability, tilted_probabilities


def test_zero_strength_recovers_base_distribution_on_support():
    scores = [math.log(.6), math.log(.2), math.log(.1)]
    assert tilted_probabilities(scores, [1., .1, .5], 0.) == pytest.approx([2/3, 2/9, 1/9])


def test_value_changes_next_token_odds_before_any_continuation():
    scores = [math.log(.8), math.log(.2)]
    probabilities = tilted_probabilities(scores, [.1, .9], 4.)
    assert probabilities[1] > probabilities[0]
    assert probabilities[1]/probabilities[0] == pytest.approx(.25*math.exp(3.2))


def test_equal_values_leave_policy_unchanged():
    assert tilted_probabilities([-1., -2.], [.5, .5], 4.) == pytest.approx(
        tilted_probabilities([-1., -2.], [.5, .5], 0.))


def test_label_probability_is_stable_and_directional():
    assert success_probability(-1000., -1000.) == .5
    assert success_probability(-1000., -1001.) == pytest.approx(1/(1+math.exp(-1)))


@pytest.mark.parametrize('beta,expected',[(0.,21),(4.,22)])
def test_actual_loop_commits_one_token_before_single_tail(monkeypatch,beta,expected):
    import asyncio
    from types import SimpleNamespace
    from power_agent.prefix_value_decoding_round127 import PrefixValueLLM
    from power_agent.full_action_semantic_sampling_round84 import FullActionSemanticLLM
    contexts=[]
    async def native(self,prefix,width,usage,temperature):
        contexts.append(list(prefix))
        if len(contexts)==1:return [11,12],[-.2,-.3],[-.2,-.3],False
        return [9],[-.1],[-.1],True
    monkeypatch.setattr(FullActionSemanticLLM,'_generate_suffix_at_temperature',native)
    model=object.__new__(PrefixValueLLM)
    model.process_generation=0;model.process_stride=2;model.process_beta=beta
    model.process_deadline=None;model.process_records=[];model.process_local_tokens=0
    model.process_emit=lambda record:None
    model._rng=SimpleNamespace(random=lambda:.5)
    model.stop_token_ids=[9]
    model.tokenizer=SimpleNamespace(decode=lambda ids,**kwargs:str(ids))
    async def next_tokens(context,usage):
        assert context==[100,11,12]
        return [21,22],[math.log(.8),math.log(.2)]
    async def values(partial,candidates,usage):
        assert partial==[11,12] and candidates==[21,22]
        return [0.,1.],[]
    model._next_tokens=next_tokens;model._values=values
    ids,q,p,stopped=asyncio.run(model._generate_suffix_at_temperature([100],80000,None,1.))
    assert stopped and ids==[11,12,expected,9]
    assert contexts==[[100],[100,11,12,expected]]
    assert model.process_records[0]['alternative_tails_generated']==0
    assert model.process_local_tokens==1


def test_original_deadline_http_timeout_preserves_timeout_semantics():
    import asyncio
    import time
    import httpx
    from types import SimpleNamespace
    from power_agent.prefix_value_decoding_round127 import PrefixValueLLM
    model=object.__new__(PrefixValueLLM)
    model.process_deadline=time.monotonic()-1
    model.api_base='http://example.test/v1'
    async def expired(*args,**kwargs):raise httpx.ReadTimeout('original deadline')
    model._client=SimpleNamespace(post=expired)
    with pytest.raises(TimeoutError,match='Original task deadline'):
        asyncio.run(model._prefill({},None))
