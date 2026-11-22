"""Official closed-thought generation header; frozen weights and native billing."""
from power_agent.early_reference_observation_agent import EarlyReferenceObservationAgent
from power_agent.experience_sampling_ablation import SamplingComputeLLM

OPEN_HEADER='<|im_start|>assistant\n<think>\n'
CLOSED_HEADER='<|im_start|>assistant\n<think>\n\n</think>\n\n'


class DirectHeaderTokenizer:
    def __init__(self,tokenizer):self.original=tokenizer

    def encode(self,text,*args,**kwargs):
        if text.endswith(OPEN_HEADER):
            text=text[:-len(OPEN_HEADER)]+CLOSED_HEADER
        return self.original.encode(text,*args,**kwargs)

    def __getattr__(self,name):return getattr(self.original,name)


class DirectActionLLM(SamplingComputeLLM):
    def __init__(self,*args,direct_action_mode=True,**kwargs):
        super().__init__(*args,**kwargs)
        self.direct_action_mode=bool(direct_action_mode)
        if self.direct_action_mode:self.tokenizer=DirectHeaderTokenizer(self.tokenizer)
        self.sampling_compute={}


class DirectActionReferenceAgent(EarlyReferenceObservationAgent):
    LLM_CLASS=DirectActionLLM

    def __init__(self,*args,direct_action_mode=True,**kwargs):
        self.direct_action_mode=bool(direct_action_mode)
        kwargs['llm_kwargs']=dict(kwargs.get('llm_kwargs')or{},direct_action_mode=self.direct_action_mode)
        super().__init__(*args,**kwargs)

    @classmethod
    def name(cls):return 'direct-action-reference-agent'

    def version(self):return '2026.10.12-round48-direct-action-prototype'

    def _sampling_target(self):
        return 'Frozen weights with disclosed thinking-mode change and optional public reference evidence; no MH or improvement guarantee'
