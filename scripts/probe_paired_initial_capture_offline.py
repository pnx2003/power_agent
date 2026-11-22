"""Zero-model pre-generation dispatch checks; native fork remains a separate canary."""
import asyncio,json,sys
from types import SimpleNamespace,MethodType
sys.path.insert(0,'/cpfs01/pnx/power_agent')
from scripts.paired_external_collection_support import ROOT,module
from power_agent.factorial_artifact_mcmc_power import ExactPolicyState
from power_agent.diagnostic_experience_power import ReturnedTokenBudget

async def main():
    base=module.PracticalExperienceMH
    originals={name:(name in base.__dict__,getattr(base,name)) for name in ('_extend_exact_state','_save_checkpoint')}
    calls=[]
    async def native_extend(self,state,*args,**kwargs):calls.append('native_extend');return state
    async def native_save(self,*args,**kwargs):calls.append('native_save');return checkpoint
    base._extend_exact_state=native_extend;base._save_checkpoint=native_save
    try:
        checkpoint=module.ArtifactCheckpoint('existing-native-root:offline','/',0)
        state=ExactPolicyState([], [checkpoint])
        chat=SimpleNamespace(messages=[{'role':'user','content':'predeclared public initial task'}])
        responses=[]
        actor=module.PairedGuideCollector.__new__(module.PairedGuideCollector)
        actor._collection_enabled=True;actor._collection_capture_batches=0;actor._pair_attempted=False
        actor._branches=SimpleNamespace();actor._retained=SimpleNamespace(turns=[])
        actor.returned_budget=ReturnedTokenBudget(131072)
        captured=[]
        async def capture(self,branches,index,session,sample_id,root_checkpoint=None):
            assert sample_id==0 and root_checkpoint is checkpoint
            assert self._collection_current==(4096,chat,'native-root-prompt',11,responses)
            assert self.returned_budget.used==0 and self._retained.turns==[]
            captured.append(dict(sample_id=sample_id,prefix_turns=[],prefix_used_tokens=0,existing_root_checkpoint_reused=True))
            calls.append('initial_capture')
            return root_checkpoint
        actor._capture_pair=MethodType(capture,actor)
        first=await actor._extend_exact_state(state,4096,0,None,chat,'native-root-prompt',11,responses,True)
        second=await actor._extend_exact_state(state,4096,0,None,chat,'native-root-prompt',11,responses,True)
        assert first is state and second is state
        assert calls==['initial_capture','native_extend','native_extend'] and len(captured)==1
        default=module.PairedGuideCollector.__new__(module.PairedGuideCollector)
        default._collection_enabled=True;default._collection_capture_batches=4;default._pair_attempted=False
        default._retained=SimpleNamespace(turns=[])
        await default._save_checkpoint(SimpleNamespace(),0,None,0)
        assert calls[-1]=='native_save' and default._pair_attempted is False
        report=dict(passed=True,model_calls=0,VM_calls=0,dispatch_order=calls,initial_capture=captured[0],
            pre_generation_capture_one_shot=True,original4_default_does_not_capture_sample0=True,
            original_exact_state_identity_preserved=True,full_root_chat_prompt_reference_preserved=True,
            native_parent_model_method_executed=False,native_fork_passed=False,
            scope='Real collection dispatcher with actual ExactPolicyState/ArtifactCheckpoint and a stub native extension; not model/VM proof')
        output=ROOT/'artifacts/paired_initial_capture_offline_probe_20261011.json';output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
    finally:
        for name,(owned,method) in originals.items():
            if owned:setattr(base,name,method)
            else:delattr(base,name)

if __name__=='__main__':asyncio.run(main())
