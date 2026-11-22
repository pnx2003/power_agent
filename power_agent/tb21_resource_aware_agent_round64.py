"""Unchanged generation arms with original task limits on every opened slot."""
from power_agent.action_prefill_reference_agent import ActionPrefillTokenizer
from power_agent.tb21_local_sampling_round61 import TB21LocalSamplingAgent


class ResourceAwareTB21Agent(TB21LocalSamplingAgent):
    def __init__(self,*args,experiment_arm='base',**kwargs):
        prefill_mh=experiment_arm=='prefill_mh128'
        super().__init__(*args,experiment_arm='mh128'if prefill_mh else experiment_arm,**kwargs)
        if prefill_mh:
            self.experiment_arm=experiment_arm
            self._llm.tokenizer=ActionPrefillTokenizer(self._llm.tokenizer)
            self._llm.action_prefill_mode=True

    async def _open_session(self,branches,index,cwd):
        # Checkpoint restore uses docker run directly in the old actor. Apply
        # the same task profile before opening either original or restored slot.
        await self._environment.apply_original_child_limits(branches)
        return await super()._open_session(branches,index,cwd)

    def version(self):
        return '2026.10.13-round64-original-task-resource-profile'
