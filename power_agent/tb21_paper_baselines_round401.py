"""Native official-TB adapters for calibrated Sentinel and calibration capture."""
import asyncio
import json

from power_agent.code_recipe_sampling_round157 import CodeRecipeAgent,CodeRecipeLLM
from power_agent.sentinel_author_round401 import Sentinel


class SentinelRecoveryComplete(Exception):
    """The author's recovery budget ended before another actor call."""


class SeededLLM(CodeRecipeLLM):
    async def _post_generate(self,payload):
        self.paper_ordinal+=1
        params=dict(payload['sampling_params'],sampling_seed=(self.paper_seed*1000003+self.paper_ordinal)%2147483647)
        return await super()._post_generate(dict(payload,sampling_params=params))


class SentinelLLM(SeededLLM):
    async def continue_action_response(self,**kwargs):
        if not kwargs['prefix_token_ids']:
            messages=kwargs['message_history']+[dict(role='user',content=kwargs['prompt'])]
            messages=await asyncio.to_thread(self.sentinel.prepare,messages)
            if self.sentinel.halted:
                # Algorithmic termination is explicit; no sampled tokens or
                # log probabilities are invented for the controller's stop.
                self.paper_emit(dict(component='author_recovery_budget_exhausted'))
                raise SentinelRecoveryComplete('Author recovery budget exhausted')
            if self.sentinel.pending_reissue:
                raise RuntimeError('A terminal tool was marked replay-safe without a host execution binding')
            kwargs=dict(kwargs,message_history=messages[:-1],prompt=messages[-1]['content'])
        response=await super().continue_action_response(**kwargs)
        self.sentinel.after_actor(response.usage.completion_tokens)
        return response


class FixedPaperAgent(CodeRecipeAgent):
    LLM_CLASS=SeededLLM

    def __init__(self,*args,registered_policy=None,paper_temperature=.7,**kwargs):
        super().__init__(*args,experiment_arm='native_stats',**kwargs)
        self._llm.paper_seed=int(kwargs.get('sampling_seed',111));self._llm.paper_ordinal=0
        self._proposal_temperature=self._incumbent_temperature=paper_temperature
        self._llm.proposal_temperature=paper_temperature
        self._llm.recipe_parameters=dict(temperature=paper_temperature,presence_penalty=0.,top_p=1.,top_k=-1)


class SentinelTerminalAgent(FixedPaperAgent):
    LLM_CLASS=SentinelLLM

    def __init__(self,*args,calibration_path,**kwargs):
        self.calibration_path=calibration_path
        super().__init__(*args,**kwargs)

    async def run(self,instruction,environment,context):
        def emit(event):
            with (self.logs_dir/'sentinel_author_round401.jsonl').open('a') as stream:
                stream.write(json.dumps(event,ensure_ascii=False)+'\n')
        self._llm.paper_emit=emit
        self._llm.sentinel=Sentinel(self.calibration_path,instruction,emit)
        try:return await super().run(instruction,environment,context)
        except SentinelRecoveryComplete:
            # The scaffold has promoted the retained environment and cleaned up
            # its branches. Return normally so Harbor runs its official verifier.
            emit(dict(component='author_recovery_complete',official_verifier_required=True))
        finally:
            context.metadata['sentinel_author_round401']=dict(author_detector=True,author_checkpoint=True,
                author_effect_policy=True,calibration_path=self.calibration_path,
                recovery_attempts=self._llm.sentinel.attempts,
                algorithmic_halt=self._llm.sentinel.halted,hidden_reward_used=False)


class CalibrationLLM(SeededLLM):
    async def continue_action_response(self,**kwargs):
        if not kwargs['prefix_token_ids']:
            self.public_capture.observe(kwargs['message_history']+[dict(role='user',content=kwargs['prompt'])])
        response=await super().continue_action_response(**kwargs)
        self.public_capture.replied(dict(usage=dict(completion_tokens=response.usage.completion_tokens)))
        return response


class CalibrationTerminalAgent(FixedPaperAgent):
    LLM_CLASS=CalibrationLLM

    async def run(self,instruction,environment,context):
        from power_agent.public_trace_round401 import PublicTrace
        self._llm.public_capture=PublicTrace(instruction,self.logs_dir/'public_calibration_trace.json')
        return await super().run(instruction,environment,context)
