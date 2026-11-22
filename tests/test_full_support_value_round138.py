import asyncio
import itertools
import math
from types import SimpleNamespace

import pytest

from power_agent.full_support_value_math_round138 import conditional_update,lower_gain,repair_native_proposal,maximum_full_tv

def test_no_critic_influence_bound_covers_interior_values_and_is_attained():
    probabilities=[.7,.15,.1];bound=maximum_full_tv(probabilities)
    achieved=[]
    for kind in ['exponential','success_moment']:
        for values in itertools.product([0.,.25,.5,.75,1.],repeat=3):
            update=conditional_update(probabilities,values,4.,kind)
            assert update['full_TV']<=bound+1e-12
            achieved.append(update['full_TV'])
    assert max(achieved)==pytest.approx(bound)

@pytest.mark.parametrize('kind',['exponential','success_moment'])
def test_exact_coupling_preserves_outside_mass_and_has_minimal_change_probability(kind):
    native=[.45,.4,.15]
    update=conditional_update(native[:2],[.15,.8],4.,kind)
    p=update['base_conditional'];q=update['guided_conditional']
    residual=[max(0.,b-a) for a,b in zip(p,q)]
    total=sum(residual)
    law=[0.,0.,native[2]];changes=0.
    for i in range(2):
        keep=min(1.,q[i]/p[i]);law[i]+=native[i]*keep
        changes+=native[i]*(1-keep)
        for j in range(2):law[j]+=native[i]*(1-keep)*residual[j]/total
    assert law==pytest.approx([.85*x for x in q]+[.15])
    assert changes==pytest.approx(update['full_TV'])
    assert repair_native_proposal(99,[1,2],update,.9,.8)==99

@pytest.mark.parametrize('kind',['exponential','success_moment'])
def test_relative_error_bound_for_all_error_cube_corners(kind):
    estimate=[.15,.5,.85];error=.1
    update=conditional_update([.2,.3,.3],estimate,4.,kind)
    p=update['base_conditional'];q=update['guided_conditional']
    for errors in itertools.product([-error,error],repeat=3):
        truth=[x+e for x,e in zip(estimate,errors)]
        actual=.8*sum((b-a)*v for a,b,v in zip(p,q,truth))
        assert actual>=lower_gain(update,error)-1e-12

def test_perfect_critic_does_not_rescue_topk_truncation():
    native=[.45,.45,.1];truth=[.1,.2,1.]
    update=conditional_update(native[:2],truth[:2],4.)
    reference=sum(p*q for p,q in zip(native,truth))
    truncated=sum(p*q for p,q in zip(update['guided_conditional'],truth[:2]))
    preserved=.9*truncated+.1
    assert truncated<reference<preserved

@pytest.mark.parametrize('kind',['exponential','success_moment'])
def test_oracle_policy_improvement_in_two_stage_stochastic_environment(kind):
    root=[.3,.4,.3];base=[[.2,.5,.3],[.5,.2,.3]]
    transitions=[[.1,.9],[.7,.3],[.4,.6]]
    def update(p,values):
        result=conditional_update(p[:2],values[:2],4.,kind)
        return [(p[0]+p[1])*x for x in result['guided_conditional']]+[p[2]]
    for rewards in itertools.product([0.,.5,1.],repeat=6):
        success=[rewards[:3],rewards[3:]]
        old=[sum(p*r for p,r in zip(pi,rs)) for pi,rs in zip(base,success)]
        root_q=[sum(t*v for t,v in zip(tr,old)) for tr in transitions]
        original=sum(p*q for p,q in zip(root,root_q))
        new_leaf=[sum(p*r for p,r in zip(update(pi,rs),rs)) for pi,rs in zip(base,success)]
        new_root=update(root,root_q)
        actual=sum(p*sum(t*v for t,v in zip(tr,new_leaf)) for p,tr in zip(new_root,transitions))
        assert actual>=original-1e-12

def test_actual_generation_loop_changes_last_native_token_before_only_continuation(monkeypatch):
    from power_agent.full_support_prefix_value_round138 import FullSupportPrefixValueLLM
    from power_agent.full_action_semantic_sampling_round84 import FullActionSemanticLLM
    calls=[]
    async def native(self,prefix,width,usage,temperature):
        calls.append(list(prefix))
        if len(calls)==1:
            self._last_native_topk=[[[math.log(.8),21,None],[math.log(.1),22,None]]]
            return [11,21],[-.2,math.log(.8)],[-.2,math.log(.8)],False
        return [9],[-.1],[-.1],True
    monkeypatch.setattr(FullActionSemanticLLM,'_generate_suffix_at_temperature',native)
    model=object.__new__(FullSupportPrefixValueLLM)
    model.process_generation=0;model.process_stride=2;model.process_deadline=None
    model.process_top_k=2;model.stop_token_ids=[9];model.process_beta=4.
    model.value_update_kind='success_moment';model.process_records=[];model.process_emit=lambda r:None
    model._rng=SimpleNamespace(random=lambda:.99)
    async def values(prefix,candidates,usage):
        assert prefix==[11] and candidates==[21,22]
        return [0.,1.],[]
    model._values=values
    ids,q,p,stopped=asyncio.run(model._generate_suffix_at_temperature([100],80000,None,1.))
    assert ids==[11,22,9] and stopped
    assert calls==[[100],[100,11,22]]
    assert model.process_records[0]['alternative_tails_generated']==0
    assert model.process_records[0]['support_mass']==pytest.approx(.9)
