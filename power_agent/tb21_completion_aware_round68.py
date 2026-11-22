"""Working command prefill with an ordinary completion-confirmation response."""
from power_agent.action_prefill_reference_agent import ACTION_INPUT_PREFILL, ActionPrefillLLM
from power_agent.direct_action_reference_agent import CLOSED_HEADER, OPEN_HEADER
from power_agent.tb21_anchored_ratio_round65 import AnchoredExperienceLLM, AnchoredRatioTB21Agent
from power_agent.tb21_local_sampling_round61 import LocalPrefixLLM


class CompletionAwareTokenizer:
    def __init__(self, original, owner):
        self.original, self.owner = original, owner

    def encode(self, text, *args, **kwargs):
        if text.endswith(OPEN_HEADER):
            suffix = '' if self.owner.completion_confirmation_mode else ACTION_INPUT_PREFILL
            text = text[:-len(OPEN_HEADER)]+CLOSED_HEADER+suffix
        return self.original.encode(text, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self.original, name)


class CompletionAwareLLM(AnchoredExperienceLLM):
    def __init__(self, *args, **kwargs):
        self.completion_confirmation_mode = False
        super().__init__(*args, **kwargs)
        if self.action_prefill_mode:
            self.tokenizer = CompletionAwareTokenizer(self.tokenizer.original, self)

    def _generation_content(self, raw, stopped):
        if self.action_prefill_mode and self.completion_confirmation_mode:
            return super(ActionPrefillLLM, self)._generation_content(raw, stopped)
        return super()._generation_content(raw, stopped)

    async def continue_action_response(self, **kwargs):
        confirmation = self.action_prefill_mode and self.completion_confirmation_mode
        if confirmation:
            # Fixed by prior public completion state before drawing any token.
            # Confirmation neither starts MH nor advances the normal-action index.
            response = await super(LocalPrefixLLM, self).continue_action_response(**kwargs)
        else:
            response = await super().continue_action_response(**kwargs)
        enabled = self.action_prefill_mode and not confirmation
        response.extra['action_prefill'].update(enabled=enabled,
            input_literal=ACTION_INPUT_PREFILL if enabled else '',
            completion_confirmation_mode=confirmation,
            mode_source='prior_public_pending_completion_state',
            mode_fixed_inside_current_response=True)
        return response


class CompletionAwareTB21Agent(AnchoredRatioTB21Agent):
    LLM_CLASS = CompletionAwareLLM

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self._llm.action_prefill_mode:
            self._llm.tokenizer = CompletionAwareTokenizer(self._llm.tokenizer.original, self._llm)
        if self.experiment_arm == 'prefill_mh128':
            self._llm.local_alpha = 1.3

    def _context_for_state(self, root_chat, root_prompt, turns):
        result = super()._context_for_state(root_chat, root_prompt, turns)
        self._llm.completion_confirmation_mode = bool(result[2])
        return result

    def version(self):
        return '2026.10.13-round68-public-completion-aware-command-prefix'
