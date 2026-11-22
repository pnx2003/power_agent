"""Exercise the actual new K1 callbacks/coordinator with offline tool fixtures.

This proves bookkeeping and cancellation retention, not native execution or
the model distribution. No constructors, endpoint, SDK or VM are invoked.
"""
import asyncio
import copy
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path[:0]=[str(ROOT/'artifacts/research_action_boundary_v2_source_20261011'),str(ROOT),
              '/cpfs01/pnx/terminal-bench-2-1']
import scripts.prototype_K1_feedback_single_tail_round28 as proto


class OfflineEnvironment:
    def __init__(self):
        self.paused=[False,False]
        self.states=[{},{}]
        self.control=[]

    async def _pause_branch_parent(self,role):
        await asyncio.sleep(0)
        self.paused[role]=True
        self.control.append(['pause',role])

    async def _unpause_branch_parent(self,role):
        self.paused[role]=False
        self.control.append(['unpause',role])


class OwnBudget:
    def __init__(self):self.used=0;self.limit=8192
    def allowance(self,n):return min(n,self.limit-self.used)
    def charge(self,n):self.used+=n


class OfflineGuide(proto.FeedbackHeadGuide):
    def __init__(self,owner,role,invalid_second):
        self._retained=NS(turns=[])
        self._retained_checkpoints=[proto.ArtifactCheckpoint('original','/',0)]
        self._retained_index=role
        self._incumbent_dirty=False
        self._incumbent_phase='idle'
        self._llm=NS(sampling_compute={})
        self.returned_budget=OwnBudget()
        self.invalid_second=invalid_second
        self.arm_initial_head(owner,role,owner._paid_ledger)

    def _retain(self,turns,checkpoints,index):
        self._retained=NS(turns=list(turns))
        self._retained_checkpoints=list(checkpoints)
        self._retained_index=index

    async def _search_saved(self,branches,chat,prompt,hostname,session,responses):
        role=self._head_role
        self.returned_budget.charge(2 if role==0 else 6)
        response=NS(extra={'generation_status':'complete'},content='paid-first-'+str(role),
                    invalid=self.invalid_second and role==1)
        responses.append(response)
        await self._select_action_response(None,chat,prompt,response,False)
        turn=self._turn_from_response(response,prompt,123+role)
        self._incumbent_session=session
        self._incumbent_dirty=True
        self._pending_action_turn=turn
        observation,pending,terminal=await self._advance_turn_in_branch(turn,session,False)
        assert observation==turn.observation
        # Native caller subsequently commits its local first-turn list once.
        self._retain([turn],[self._retained_checkpoints[0],self._retained_checkpoints[-1]],role)
        self.returned_budget.charge(3)
        self._head_coordinator._environment.states[role]['selected_tail']=True
        self._llm.sampling_compute['offline_tail_calls']=1


def parse_turn(self,response,prompt,seed):
    return NS(response=response,feedback='ERROR: invalid first action'if response.invalid else '',
        sample_id=1,observation='',terminal_output='',timeout_occurred=False,
        pending_completion_after=False,terminal=False)


async def execute_first(self,turn,session,pending,**kwargs):
    role=self._head_role
    owner=self._head_coordinator
    owner._environment.states[role].update(marker='own-'+str(role),shell_export='state-'+str(role))
    turn.observation=turn.terminal_output='actual-offline-tool-feedback-'+str(role)
    return turn.observation,False,False


async def run_case(invalid_second):
    owner=object.__new__(proto.FeedbackSingleTailPrototype)
    owner._prototype_mode='argmax'
    owner._retained=NS(turns=[])
    owner._retained_index=0
    owner._retained_checkpoints=[proto.ArtifactCheckpoint('original','/',0)]
    owner.returned_budget=OwnBudget()
    owner._scorer_token_reserve=0
    owner._environment=OfflineEnvironment()
    owner._branches=NS(branch_containers=[0,1])
    owner._protocol_deadline=time.monotonic()+510
    owner._sampling_deadline=owner._protocol_deadline
    owner._clock=time.monotonic
    owner.prototype_record={}
    async def budget(awaitable,*args):return await awaitable
    owner._run_with_sampling_budget=budget
    owner._make_head_helper=lambda role:OfflineGuide(owner,role,invalid_second)
    def scorer(first,second,barrier):
        assert owner._environment.paused==[True,True]
        assert first['branch_index']==0 and second['branch_index']==1
        assert first['observation']=='actual-offline-tool-feedback-0'
        assert second['observation']=='actual-offline-tool-feedback-1'
        return proto.ScorerResult(1.)
    owner._injected_scorer=scorer
    error=None
    async def open_other(*args):return NS(role=1)
    with patch.object(proto.PracticalExperienceMH,'_turn_from_response',parse_turn),\
         patch.object(proto.PracticalExperienceMH,'_advance_turn_in_branch',execute_first),\
         patch.object(proto.ArtifactMCMCPower,'_open_session',open_other),\
         patch.object(proto,'_clone_chat',lambda c:copy.deepcopy(c)):
        try:
            await owner._search_saved(owner._branches,NS(messages=[],_model=None),'public instruction',
                                     'offline',NS(role=0),[])
        except proto.InitialHeadMissing as exc:error=str(exc)
    record=owner.prototype_record
    assert owner._retained_index==(0 if invalid_second else 1)
    assert len(owner._retained.turns)==1
    assert owner._retained.turns[0].observation=='actual-offline-tool-feedback-'+str(owner._retained_index)
    assert not owner._incumbent_dirty
    assert not owner._environment.paused[owner._retained_index]
    assert owner.returned_budget.used==(8 if invalid_second else 11)
    if invalid_second:
        assert error=='first_response_parser_rejected_no_tool_execution'
        assert record['fallback']['role']==0
        assert owner._environment.states==[dict(marker='own-0',shell_export='state-0'),{}]
        assert record['paid_ledger']['selected_tail']==0
    else:
        assert error is None
        assert record['paid_ledger']['heads']==[2,6]
        assert record['paid_ledger']['selected_tail']==3
        assert owner._environment.states==[dict(marker='own-0',shell_export='state-0'),
            dict(marker='own-1',shell_export='state-1',selected_tail=True)]
    return dict(invalid_first_secondary=invalid_second,error=error,selected_role=owner._retained_index,
        paid_ledger=record['paid_ledger'],retained_first_observation=owner._retained.turns[0].observation,
        states=owner._environment.states,control=owner._environment.control,
        fallback=record.get('fallback'),passed=True)


async def main():
    rows=[await run_case(False),await run_case(True)]
    output=ROOT/'artifacts/K1_feedback_single_tail_offline_review_round28_20261012.json'
    result=dict(passed=True,source=str(ROOT/'scripts/prototype_K1_feedback_single_tail_round28.py'),
        fixtures=rows,API_model_VM_calls=0,native_tool_execution_proved=False,
        scope='Actual new callback/coordinator with mocked original tool/parser methods; bookkeeping and first-boundary retention only.')
    output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(artifact=str(output),passed=True,API_model_VM_calls=0)))


if __name__=='__main__':asyncio.run(main())
