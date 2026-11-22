import asyncio
import math
import json
from types import SimpleNamespace

import pytest

from power_agent.learned_prefix_value_round135 import LearnedPrefixValueLLM
from power_agent.prefix_value_decoding_round127 import PrefixValueLLM


def test_compiled_critic_scores_candidates_and_charges_every_generated_bit():
    model=object.__new__(LearnedPrefixValueLLM);payloads=[];charges=[];usage_rows=[]
    model.process_deadline=None;model.api_base='http://model.test/v1';model.learned_processor='serialized-critic'
    model.learned_head={'fold':0};model.critic_generated_tokens=0
    model.returned_budget=SimpleNamespace(charge=charges.append)
    model._critic_inputs=lambda partial,candidates:([[1,32],[1,33],[2,32],[2,33]],[[32],[33]])
    async def post(url,*,json,timeout):
        assert url=='http://model.test/generate';payloads.append(json)
        rows=[dict(meta_info=dict(completion_tokens=1,output_top_logprobs=[[[math.log(p),32,None],[math.log(1-p),33,None]]])) for p in [.8,.3]]
        return SimpleNamespace(raise_for_status=lambda:None,json=lambda:rows)
    model._client=SimpleNamespace(post=post)
    usage=SimpleNamespace(add_meta=lambda meta,**kw:usage_rows.append(meta))
    values,scores=asyncio.run(model._values([100],[11,12],usage))
    assert values==pytest.approx([.8,.3])
    assert payloads[0]['input_ids']==[[1],[2]]
    assert 'token_ids_logprob' not in payloads[0]
    assert payloads[0]['sampling_params']['max_new_tokens']==1
    assert len(scores)==4 and charges==[1,1] and model.critic_generated_tokens==2 and len(usage_rows)==2


@pytest.mark.parametrize('stride',[64,256])
def test_learned_cadence_overrides_legacy_constructor_and_rejects_training_overlap(tmp_path,monkeypatch,stride):
    head=tmp_path/'head.json';processor=tmp_path/'processor.json'
    head.write_text(json.dumps(dict(training_tasks=['training-task'],coef=[.2,.3],scale=[1.,1.],mean=[0.,0.],anchor_ids=[32,33],intercept=0.,fold=-1)))
    processor.write_text(json.dumps(dict(compiled_value='serialized')))
    def init(self,*args,**kwargs):self.process_stride=kwargs['process_stride']
    monkeypatch.setattr(PrefixValueLLM,'__init__',init)
    model=LearnedPrefixValueLLM(process_head_path=str(head),process_target_task='held-out-task',process_processor_path=str(processor),learned_stride=stride,process_stride=256)
    assert model.process_stride==stride
    with pytest.raises(ValueError,match='overlaps'):
        LearnedPrefixValueLLM(process_head_path=str(head),process_target_task='training-task',process_processor_path=str(processor))
