"""Terminus-2 adapter that strictly recovers Qwen completion token IDs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from harbor.agents.terminus_2.terminus_2 import Terminus2
from harbor.llms.base import BaseLLM, LLMBackend, LLMResponse
from harbor.llms.lite_llm import LiteLLM


class TokenAlignedLiteLLM(LiteLLM):
    """LiteLLM backend with locally verified prompt/completion token IDs.

    SGLang exposes one decoded token string for each returned logprob but its
    current OpenAI adapter omits numeric IDs. We accept an ID only when the
    exact model tokenizer maps that string to one token. Any ambiguous mapping
    invalidates the whole completion-ID list.
    """

    def __init__(self, *args: Any, tokenizer_path: str, **kwargs: Any) -> None:
        from jinja2.sandbox import ImmutableSandboxedEnvironment
        from tokenizers import Tokenizer

        super().__init__(*args, **kwargs)
        root = Path(tokenizer_path)
        self._telemetry_tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        tokenizer_config = json.loads((root / "tokenizer_config.json").read_text(encoding="utf-8"))
        environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)

        def raise_exception(message: str) -> None:
            raise ValueError(message)

        environment.globals["raise_exception"] = raise_exception
        self._chat_template = environment.from_string(tokenizer_config["chat_template"])
        self._telemetry_prompt_ids: list[int] | None = None

    def _extract_token_ids(self, response: Any) -> tuple[list[int] | None, list[int] | None]:
        provider_prompt, provider_completion = super()._extract_token_ids(response)
        if provider_completion:
            return provider_prompt or self._telemetry_prompt_ids, provider_completion
        try:
            content = response.get("choices", [])[0].get("logprobs", {}).get("content", [])
            completion_ids: list[int] = []
            for token_data in content:
                token = token_data.get("token")
                if not isinstance(token, str):
                    return self._telemetry_prompt_ids, None
                ids = self._telemetry_tokenizer.encode(token, add_special_tokens=False).ids
                if len(ids) != 1:
                    return self._telemetry_prompt_ids, None
                raw_bytes = token_data.get("bytes")
                if isinstance(raw_bytes, list):
                    decoded = self._telemetry_tokenizer.decode(ids, skip_special_tokens=False)
                    if decoded.encode("utf-8", errors="replace") != bytes(raw_bytes):
                        return self._telemetry_prompt_ids, None
                completion_ids.append(int(ids[0]))
            return self._telemetry_prompt_ids, completion_ids or None
        except (KeyError, IndexError, TypeError, ValueError, UnicodeEncodeError):
            return self._telemetry_prompt_ids, None

    async def call(
        self,
        prompt: str,
        message_history: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        message_history = message_history or []
        messages = message_history + [{"role": "user", "content": prompt}]
        try:
            rendered = self._chat_template.render(
                messages=messages,
                tools=None,
                add_generation_prompt=True,
                add_vision_id=False,
            )
            ids = self._telemetry_tokenizer.encode(rendered, add_special_tokens=False).ids
            self._telemetry_prompt_ids = [int(value) for value in ids]
        except (TypeError, ValueError):
            self._telemetry_prompt_ids = None
        response = await super().call(prompt, message_history=message_history, **kwargs)
        if (
            response.prompt_token_ids is not None
            and response.usage is not None
            and len(response.prompt_token_ids) != response.usage.prompt_tokens
        ):
            response.prompt_token_ids = None
        if (
            response.completion_token_ids is not None
            and response.logprobs is not None
            and len(response.completion_token_ids) != len(response.logprobs)
        ):
            response.completion_token_ids = None
        return response


class TelemetryTerminus(Terminus2):
    """Stock Terminus-2 behavior with stricter rollout telemetry."""

    def _init_llm(
        self,
        llm_backend: LLMBackend | str,
        model_name: str,
        temperature: float | None,
        collect_rollout_details: bool,
        llm_kwargs: dict[str, Any] | None,
        api_base: str | None,
        session_id: str | None,
        max_thinking_tokens: int | None,
        reasoning_effort: str | None,
        model_info: dict[str, Any] | None,
        use_responses_api: bool,
    ) -> BaseLLM:
        options = dict(llm_kwargs or {})
        tokenizer_path = options.pop("tokenizer_path", None)
        backend = llm_backend.value if isinstance(llm_backend, LLMBackend) else llm_backend
        if backend != LLMBackend.LITELLM.value or not tokenizer_path:
            return super()._init_llm(
                llm_backend,
                model_name,
                temperature,
                collect_rollout_details,
                options,
                api_base,
                session_id,
                max_thinking_tokens,
                reasoning_effort,
                model_info,
                use_responses_api,
            )
        if temperature is not None:
            options["temperature"] = temperature
        return TokenAlignedLiteLLM(
            model_name=model_name,
            api_base=api_base,
            collect_rollout_details=collect_rollout_details,
            session_id=session_id,
            max_thinking_tokens=max_thinking_tokens,
            reasoning_effort=reasoning_effort,
            model_info=model_info,
            use_responses_api=use_responses_api,
            tokenizer_path=str(tokenizer_path),
            **options,
        )
