import asyncio
from types import SimpleNamespace
from unittest.mock import patch
from power_agent.original_reference_hard_transport import OriginalReferenceHardTransport
from power_agent.repair_conditioned_ordinal_transport import RepairConditionedOrdinalTransport,REPAIR_PROPOSAL_PROTOCOL


def test_proposal_conditions_on_unexecuted_primary_without_rewriting_actor_history():
    actor=object.__new__(RepairConditionedOrdinalTransport);events=[];calls=[]
    actor._event=lambda name,**kw:events.append((name,kw))
    chat=SimpleNamespace(messages=[{'role':'user','content':'observed state'}])
    current=SimpleNamespace(content='primary intention',completion_token_ids=[1,2])
    async def generate(self,chat,prompt,seed,current=None):
        calls.append((prompt,seed,current));return SimpleNamespace(extra={})
    with patch.object(OriginalReferenceHardTransport,'_generate_action_candidate',generate):
        response=asyncio.run(actor._generate_action_candidate(chat,'state',7,current))
    assert calls==[('state'+REPAIR_PROPOSAL_PROTOCOL+'primary intention',7,current)]
    assert chat.messages==[{'role':'user','content':'observed state'}]
    assert current.content=='primary intention' and current.completion_token_ids==[1,2]
    assert response.extra['proposal_conditions_on_primary_response']
    assert events[0][1]['hidden_reward_used_online'] is False
