"""Keep empty command arrays available for completion confirmation."""
from power_agent.action_prefill_reference_agent import ActionPrefillLLM
from power_agent.direct_action_reference_agent import CLOSED_HEADER, OPEN_HEADER
from power_agent.tb21_anchored_ratio_round65 import AnchoredExperienceLLM, AnchoredRatioTB21Agent


ACTION_ARRAY_PREFILL = '{"analysis":"","plan":"","commands":['


class ActionArrayTokenizer:
    def __init__(self, original):
        self.original = original

    def encode(self, text, *args, **kwargs):
        if text.endswith(OPEN_HEADER):
            text = text[:-len(OPEN_HEADER)]+CLOSED_HEADER+ACTION_ARRAY_PREFILL
        return self.original.encode(text, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self.original, name)


class FlexiblePrefixLLM(AnchoredExperienceLLM):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.action_prefill_mode:
            self.tokenizer = ActionArrayTokenizer(self.tokenizer.original)

    def _generation_content(self, raw, stopped):
        if not self.action_prefill_mode:
            return super()._generation_content(raw, stopped)
        if not stopped:
            return '', raw, 'length'
        return super(ActionPrefillLLM, self)._generation_content(
            ACTION_ARRAY_PREFILL+raw, stopped)

    async def continue_action_response(self, **kwargs):
        response = await super().continue_action_response(**kwargs)
        response.extra['action_prefill']['input_literal'] = (
            ACTION_ARRAY_PREFILL if self.action_prefill_mode else '')
        return response


class FlexiblePrefixTB21Agent(AnchoredRatioTB21Agent):
    LLM_CLASS = FlexiblePrefixLLM

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self._llm.action_prefill_mode:
            # The parent's combined arms install a tokenizer after LLM init.
            self._llm.tokenizer = ActionArrayTokenizer(self._llm.tokenizer.original)
        if self.experiment_arm == 'prefill_mh128':
            self._llm.local_alpha = 1.3

    def version(self):
        return '2026.10.13-round66-empty-command-completion-compatible'
