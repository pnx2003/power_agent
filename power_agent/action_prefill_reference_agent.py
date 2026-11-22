"""Fixed input action-schema prefix; only native suffix tokens are sampled."""
from power_agent.direct_action_reference_agent import (
    CLOSED_HEADER, OPEN_HEADER, DirectActionLLM, DirectActionReferenceAgent,
)


ACTION_INPUT_PREFILL = '{"analysis":"","plan":"","commands":[{"keystrokes":"'


class ActionPrefillTokenizer:
    def __init__(self, tokenizer):
        self.original = tokenizer

    def encode(self, text, *args, **kwargs):
        if text.endswith(OPEN_HEADER):
            text = text[:-len(OPEN_HEADER)] + CLOSED_HEADER + ACTION_INPUT_PREFILL
        return self.original.encode(text, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self.original, name)


class ActionPrefillLLM(DirectActionLLM):
    def __init__(self, *args, action_prefill_mode=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.action_prefill_mode = bool(action_prefill_mode)
        if self.action_prefill_mode:
            self.tokenizer = ActionPrefillTokenizer(self.tokenizer)

    def _generation_content(self, raw, stopped):
        if not self.action_prefill_mode:
            return super()._generation_content(raw, stopped)
        if not stopped:
            return '', raw, 'length'
        # The literal was supplied as model INPUT. Reconstruct the action for
        # the existing parser; never put that literal in emitted token IDs.
        return super()._generation_content(ACTION_INPUT_PREFILL + raw, stopped)

    async def continue_action_response(self, **kwargs):
        response = await super().continue_action_response(**kwargs)
        response.extra['action_prefill'] = dict(enabled=self.action_prefill_mode,
            input_literal=ACTION_INPUT_PREFILL if self.action_prefill_mode else '',
            sampled_prefix_tokens=0, physical_suffix_tokens=len(response.completion_token_ids or []),
            reconstructed_content_from_input_and_suffix=self.action_prefill_mode,
            density_scope='Native emitted suffix conditional on fixed input prefix and context; no original whole-JSON density claim.' if self.action_prefill_mode else 'Unchanged native response policy',
            synthetic_output_IDs_or_logprobs_added=False)
        return response


class ActionPrefillReferenceAgent(DirectActionReferenceAgent):
    LLM_CLASS = ActionPrefillLLM

    def __init__(self, *args, action_prefill_mode=True, **kwargs):
        self.action_prefill_mode = bool(action_prefill_mode)
        kwargs['llm_kwargs'] = dict(kwargs.get('llm_kwargs') or {},
            action_prefill_mode=self.action_prefill_mode)
        super().__init__(*args, **kwargs)

    @classmethod
    def name(cls):
        return 'action-prefill-reference-agent'

    def version(self):
        return '2026.10.13-round56-input-action-prefix'

    def _sampling_target(self):
        return 'Fixed input action-schema prefix and native conditional suffix; MH disabled, no original whole-JSON or improvement guarantee'
