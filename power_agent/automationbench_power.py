"""Trajectory-level power MCMC for AutomationBench's API tool environment.

Each accepted prefix stores both the exact conversation and a deep copy of the
simulated WorldState. Proposals branch from those checkpoints without replaying
previous tool calls.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import math
import os
import random
import re
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx


class ProtocolError(ValueError):
    """A generated assistant turn is not a complete Qwen tool-protocol response."""


@dataclass
class CompletionSample:
    raw_text: str
    token_ids: list[int]
    base_logprobs: list[float]
    proposal_logprobs: list[float]
    stopped: bool
    prompt_tokens: int
    generation_tokens: int
    model_requests: int
    proposal_seconds: float
    scoring_seconds: float
    cached_prompt_tokens: int = 0
    scoring_cached_prompt_tokens: int = 0


class CompletionSampler(Protocol):
    async def sample(
        self,
        messages: list[dict[str, Any]],
        tool_schemas: list[dict[str, Any]],
        *,
        seed: int,
        partial_token_ids: list[int] | None = None,
        max_new_tokens: int | None = None,
    ) -> CompletionSample: ...


class SGLangCompletionSampler:
    """Sample and rescore exact Qwen completions through SGLang /generate."""

    def __init__(
        self,
        *,
        model_name: str,
        api_base: str,
        tokenizer_path: str,
        alpha: float,
        proposal_temperature: float,
        max_output_tokens: int,
        context_limit: int,
        seed: int,
        request_timeout_sec: float = 900.0,
        sglang_dual_logprobs: bool = False,
    ) -> None:
        from transformers import AutoTokenizer
        if not 0.0 < proposal_temperature <= 1.0:
            raise ValueError("proposal_temperature must be in (0, 1]")
        if max_output_tokens <= 0 or context_limit <= max_output_tokens:
            raise ValueError("context_limit must exceed max_output_tokens")
        self.model_name = model_name
        self.alpha = alpha
        self.proposal_temperature = proposal_temperature
        self.max_output_tokens = max_output_tokens
        self.context_limit = context_limit
        self.sglang_dual_logprobs = sglang_dual_logprobs
        self.api_base = api_base.rstrip("/")
        if self.api_base.endswith("/v1"):
            self.api_base = self.api_base[:-3]
        api_key = os.environ.get("OPENAI_API_KEY", "EMPTY")
        self._client = httpx.AsyncClient(
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=request_timeout_sec,
            trust_env=False,
        )
        self.hf_tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_path, trust_remote_code=True
        )
        vocabulary = self.hf_tokenizer.get_vocab()
        stop_ids: list[int] = []
        for token_id in (
            vocabulary.get("<|im_end|>"),
            self.hf_tokenizer.eos_token_id,
            vocabulary.get("<|endoftext|>"),
        ):
            if isinstance(token_id, int) and token_id >= 0 and token_id not in stop_ids:
                stop_ids.append(token_id)
        self.stop_token_ids = stop_ids
        del seed
        if self.hf_tokenizer.eos_token_id is None:
            raise ValueError("Qwen tokenizer has no EOS token")

    async def _post_generate(self, payload: dict[str, Any]) -> dict[str, Any]:
        error: Exception | None = None
        for attempt in range(3):
            try:
                response = await self._client.post(f"{self.api_base}/generate", json=payload)
                response.raise_for_status()
                data = response.json()
                if isinstance(data, list):
                    if len(data) != 1:
                        raise RuntimeError(f"unexpected SGLang batch response length: {len(data)}")
                    data = data[0]
                if not isinstance(data, dict):
                    raise RuntimeError("SGLang returned a non-object response")
                return data
            except (httpx.HTTPError, ValueError, RuntimeError) as exc:
                error = exc
                if attempt < 2:
                    await asyncio.sleep(2**attempt)
        raise RuntimeError("SGLang /generate failed after three attempts") from error

    async def sample(
        self,
        messages: list[dict[str, Any]],
        tool_schemas: list[dict[str, Any]],
        *,
        seed: int,
        partial_token_ids: list[int] | None = None,
        max_new_tokens: int | None = None,
    ) -> CompletionSample:
        prompt = self.hf_tokenizer.apply_chat_template(
            messages,
            tools=tool_schemas,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        prompt_ids = self.hf_tokenizer.encode(prompt, add_special_tokens=False)
        partial_ids = list(partial_token_ids or [])
        prompt_ids.extend(partial_ids)
        requested_tokens = self.max_output_tokens if max_new_tokens is None else max_new_tokens
        max_new_tokens = min(
            requested_tokens,
            self.max_output_tokens - len(partial_ids),
            self.context_limit - len(prompt_ids) - 1,
        )
        if max_new_tokens <= 0:
            raise RuntimeError(
                f"turn or context token limit exhausted: prompt={len(prompt_ids)}, limit={self.context_limit}"
            )
        generation_payload = {
            "input_ids": prompt_ids,
            "sampling_params": {
                "max_new_tokens": max_new_tokens,
                "temperature": self.proposal_temperature,
                "top_p": 1.0,
                "top_k": -1,
                "stop_token_ids": self.stop_token_ids,
                "skip_special_tokens": False,
                "no_stop_trim": True,
                "sampling_seed": int(seed),
            },
            "return_logprob": True,
            "return_text_in_logprobs": False,
            "logprob_start_len": max(len(prompt_ids) - 1, 0),
        }
        if self.sglang_dual_logprobs:
            generation_payload["token_ids_logprob"] = [-1]
        started = time.monotonic()
        data = await self._post_generate(generation_payload)
        generation_seconds = time.monotonic() - started
        meta = data.get("meta_info") or {}
        token_ids = [int(token_id) for token_id in data.get("output_ids") or []]
        proposal_rows = meta.get("output_token_logprobs") or []
        if len(token_ids) != len(proposal_rows):
            raise RuntimeError("SGLang output IDs and proposal logprobs are misaligned")
        proposal_logprobs: list[float] = []
        for token_id, row in zip(token_ids, proposal_rows, strict=True):
            if not isinstance(row, (list, tuple)) or len(row) < 2 or int(row[1]) != token_id:
                raise RuntimeError("SGLang proposal logprob token does not match generated token")
            proposal_logprobs.append(float(row[0]))

        base_logprobs: list[float] = []
        scoring_seconds = 0.0
        scoring_cached_prompt_tokens = 0
        if token_ids and self.sglang_dual_logprobs:
            base_rows = meta.get("output_token_ids_logprobs") or []
            if len(base_rows) != len(token_ids):
                raise RuntimeError("SGLang dual logprobs are missing output rows")
            for token_id, row in zip(token_ids, base_rows, strict=True):
                if not isinstance(row, list) or len(row) != 1:
                    raise RuntimeError("SGLang dual logprob row must contain one token")
                item = row[0]
                if not isinstance(item, (list, tuple)) or len(item) < 2 or int(item[1]) != token_id:
                    raise RuntimeError("SGLang dual logprob token does not match generated token")
                base_logprobs.append(float(item[0]))
        elif token_ids:
            score_payload = {
                "input_ids": prompt_ids + token_ids,
                "sampling_params": {"max_new_tokens": 0, "temperature": 1.0},
                "return_logprob": True,
                "return_text_in_logprobs": False,
                "logprob_start_len": max(len(prompt_ids) - 1, 0),
            }
            score_started = time.monotonic()
            scored = await self._post_generate(score_payload)
            scoring_seconds = time.monotonic() - score_started
            scoring_cached_prompt_tokens = int((scored.get("meta_info") or {}).get("cached_tokens") or 0)
            input_rows = (scored.get("meta_info") or {}).get("input_token_logprobs") or []
            suffix_rows = input_rows[1:] if prompt_ids else input_rows
            for row in suffix_rows:
                if row and row[0] is not None:
                    base_logprobs.append(float(row[0]))
            if len(base_logprobs) != len(token_ids):
                raise RuntimeError(
                    "SGLang base rescoring did not return one logprob per sampled token: "
                    f"expected={len(token_ids)} actual={len(base_logprobs)}"
                )

        finish = meta.get("finish_reason") or {}
        stopped = finish.get("type") == "stop" or any(
            token_id in self.stop_token_ids for token_id in token_ids
        )
        raw_text = self.decode(token_ids)
        return CompletionSample(
            raw_text=raw_text,
            token_ids=token_ids,
            base_logprobs=base_logprobs,
            proposal_logprobs=proposal_logprobs,
            stopped=stopped,
            prompt_tokens=len(prompt_ids),
            generation_tokens=len(token_ids),
            model_requests=1 + int(bool(token_ids) and not self.sglang_dual_logprobs),
            proposal_seconds=generation_seconds,
            scoring_seconds=scoring_seconds,
            cached_prompt_tokens=int(meta.get("cached_tokens") or 0),
            scoring_cached_prompt_tokens=scoring_cached_prompt_tokens,
        )

    def decode(self, token_ids: list[int]) -> str:
        return self.hf_tokenizer.decode(
            token_ids,
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )

    async def close(self) -> None:
        await self._client.aclose()


@dataclass
class ParsedTurn:
    reasoning: str | None
    content: str | None
    tool_calls: list[dict[str, Any]]


@dataclass
class TrajectoryTurn:
    response_text: str
    token_ids: list[int]
    base_logprobs: list[float]
    proposal_logprobs: list[float]
    assistant_message: dict[str, Any]
    tool_messages: list[dict[str, Any]]
    tool_calls: list[dict[str, Any]]
    terminal: bool
    seed: int
    world_after: Any = field(repr=False)
    world_sha256: str = ""
    prompt_tokens: int = 0
    generation_tokens: int = 0
    model_requests: int = 0
    proposal_seconds: float = 0.0
    scoring_seconds: float = 0.0

    @property
    def base_score(self) -> float:
        return sum(self.base_logprobs)

    @property
    def proposal_score(self) -> float:
        return sum(self.proposal_logprobs)

    def trace_record(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "response_text": self.response_text,
            "token_count": len(self.token_ids),
            "base_logprob_sum": self.base_score,
            "proposal_logprob_sum": self.proposal_score,
            "base_logprob_token_count": len(self.base_logprobs),
            "proposal_logprob_token_count": len(self.proposal_logprobs),
            "prompt_tokens": self.prompt_tokens,
            "tool_calls": self.tool_calls,
            "tool_messages": self.tool_messages,
            "terminal": self.terminal,
            "world_after_sha256": self.world_sha256,
            "model_requests": self.model_requests,
            "proposal_seconds": self.proposal_seconds,
            "scoring_seconds": self.scoring_seconds,
        }


@dataclass
class MCMCState:
    turns: list[TrajectoryTurn]

    @property
    def base_score(self) -> float:
        return sum(turn.base_score for turn in self.turns)

    @property
    def proposal_score(self) -> float:
        return sum(turn.proposal_score for turn in self.turns)

    @property
    def terminal(self) -> bool:
        return bool(self.turns and self.turns[-1].terminal)


def world_fingerprint(world: Any) -> str:
    if hasattr(world, "model_dump"):
        data = world.model_dump(mode="json")
    elif hasattr(world, "dict"):
        data = world.dict()
    else:
        data = world
    payload = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def clone_world(world: Any) -> Any:
    """Make a branch checkpoint without executing prior actions again."""
    if hasattr(world, "model_copy"):
        return world.model_copy(deep=True)
    return copy.deepcopy(world)


def _strip_none_values(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _strip_none_values(item) for key, item in value.items() if item is not None}
    if isinstance(value, list):
        return [_strip_none_values(item) for item in value if item is not None]
    return value


def _compute_allowed_services(
    world_type: Any,
    initial_state: dict[str, Any],
    assertions: list[dict[str, Any]],
    zapier_tools: list[str],
) -> list[str]:
    fields = sorted(
        (str(name) for name in world_type.model_fields if name != "meta"),
        key=len,
        reverse=True,
    )
    allowed: set[str] = {
        name for name in initial_state if name != "meta" and name in world_type.model_fields
    }
    names = [str(item.get("type", "")) for item in assertions]
    names.extend(str(item) for item in zapier_tools)
    for name in names:
        for field_name in fields:
            if name == field_name or name.startswith(field_name + "_"):
                allowed.add(field_name)
                break
    return sorted(allowed)


def trajectory_messages(
    root_messages: list[dict[str, Any]], turns: list[TrajectoryTurn]
) -> list[dict[str, Any]]:
    messages = copy.deepcopy(root_messages)
    for turn in turns:
        messages.append(copy.deepcopy(turn.assistant_message))
        messages.extend(copy.deepcopy(turn.tool_messages))
    return messages


def build_root_messages(prompt: Any, system_prompt: str) -> list[dict[str, Any]]:
    messages = [{"role": "system", "content": system_prompt}]
    if isinstance(prompt, str):
        messages.append({"role": "user", "content": prompt})
    elif isinstance(prompt, list):
        for item in prompt:
            if not isinstance(item, dict):
                continue
            role = str(item.get("role") or "user")
            if role == "system":
                messages[0]["content"] = str(item.get("content") or "")
                continue
            content = item.get("content")
            if isinstance(content, list):
                content = "\n".join(
                    str(block.get("text", ""))
                    for block in content
                    if isinstance(block, dict) and block.get("text") is not None
                )
            messages.append({"role": role, "content": str(content or "")})
    if not any(message["role"] == "user" for message in messages):
        raise ValueError("AutomationBench task prompt has no user message")
    return messages


def log_acceptance_ratio(current: MCMCState, proposed: MCMCState, alpha: float) -> float:
    """MH ratio for p(trajectory)^alpha with q_T suffix proposals and uniform turn cuts."""
    if not current.turns or not proposed.turns:
        return -math.inf
    return (
        alpha * (proposed.base_score - current.base_score)
        + current.proposal_score
        - proposed.proposal_score
        + math.log(len(current.turns))
        - math.log(len(proposed.turns))
    )


def _schema_properties(tool_schemas: list[dict[str, Any]]) -> dict[str, dict[str, dict[str, Any]]]:
    output: dict[str, dict[str, dict[str, Any]]] = {}
    for schema in tool_schemas:
        function = schema.get("function", schema)
        name = function.get("name")
        parameters = function.get("parameters") or {}
        if name:
            output[str(name)] = parameters.get("properties", {}) or {}
    return output


def _coerce_parameter(value: str, schema: dict[str, Any]) -> Any:
    kind = schema.get("type")
    if kind in {"integer", "number", "boolean", "object", "array"}:
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            if kind == "integer":
                return int(value)
            if kind == "number":
                return float(value)
            raise
    return value


def _parse_parameters(block: str, schemas: dict[str, Any]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    cursor = 0
    # Qwen emits both inline and newline-delimited parameter values.
    marker = re.compile(r"<parameter=([^>\n]+)>(?:[ \t]*\r?\n|[ \t]*)")
    while cursor < len(block):
        while cursor < len(block) and block[cursor].isspace():
            cursor += 1
        if cursor == len(block):
            break
        match = marker.match(block, cursor)
        if not match:
            raise ProtocolError("unexpected content inside a function call")
        key = match.group(1).strip()
        end = block.find("</parameter>", match.end())
        if end < 0:
            raise ProtocolError(f"unterminated parameter {key!r}")
        value = block[match.end() : end]
        if value.endswith("\r\n"):
            value = value[:-2]
        elif value.endswith("\n"):
            value = value[:-1]
        if value.startswith("\n"):
            value = value[1:]
        output[key] = _coerce_parameter(value, schemas.get(key, {}))
        cursor = end + len("</parameter>")
    return output


def parse_qwen_tool_response(
    raw_text: str, tool_schemas: list[dict[str, Any]]
) -> ParsedTurn:
    """Parse the Qwen chat-template XML tool-call representation."""
    text = raw_text.replace("<|im_end|>", "").replace("<|endoftext|>", "")
    text = text.strip()
    if text.startswith("<think>"):
        text = text[len("<think>") :].lstrip("\r\n")
    reasoning: str | None = None
    if "</think>" in text:
        reasoning, text = text.split("</think>", 1)
        reasoning = reasoning.strip() or None
        text = text.lstrip("\r\n")

    if "<tool_call>" not in text:
        content = text.strip()
        if not content and reasoning is None:
            raise ProtocolError("empty assistant response")
        return ParsedTurn(reasoning, content or None, [])

    properties = _schema_properties(tool_schemas)
    calls: list[dict[str, Any]] = []
    cursor = 0
    content_parts: list[str] = []
    call_start = re.compile(r"<tool_call>\s*<function=([^>\n]+)>\s*")
    while cursor < len(text):
        start = text.find("<tool_call>", cursor)
        if start < 0:
            trailing = text[cursor:]
            if trailing.strip():
                raise ProtocolError("non-whitespace text follows a tool call")
            break
        prefix = text[cursor:start]
        if not calls:
            content_parts.append(prefix)
        elif prefix.strip():
            raise ProtocolError("text between tool calls is not allowed")
        match = call_start.match(text, start)
        if not match:
            raise ProtocolError("malformed <tool_call> block")
        name = match.group(1).strip()
        function_end = text.find("</function>", match.end())
        if function_end < 0:
            raise ProtocolError(f"unterminated function call {name!r}")
        close_tag = "</tool_call>"
        call_end = text.find(close_tag, function_end + len("</function>"))
        if call_end < 0:
            raise ProtocolError(f"unterminated tool call {name!r}")
        params = text[match.end() : function_end]
        args = _parse_parameters(params, properties.get(name, {}))
        calls.append({"name": name, "arguments": args})
        cursor = call_end + len(close_tag)

    if not calls:
        raise ProtocolError("tool-call marker did not contain a complete call")
    return ParsedTurn(reasoning, "".join(content_parts).strip() or None, calls)


def build_assistant_message(parsed: ParsedTurn) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant"}
    if parsed.content is not None:
        message["content"] = parsed.content
    if parsed.reasoning is not None:
        message["reasoning_content"] = parsed.reasoning
    if parsed.tool_calls:
        message["tool_calls"] = [
            {
                "type": "function",
                "function": {
                    "name": call["name"],
                    "arguments": call["arguments"],
                },
            }
            for call in parsed.tool_calls
        ]
    return message


def normalize_nullable_api_fetch_args(name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name != "api_fetch":
        return args
    return {
        key: None if key in {"params", "body"} and isinstance(value, str)
        and value in {"null", "None"} else value
        for key, value in args.items()
    }


def call_tool(api_functions: dict[str, Any], world: Any, call: dict[str, Any]) -> str:
    name = str(call.get("name", ""))
    args = call.get("arguments")
    if not isinstance(args, dict):
        return json.dumps({"error": {"message": "tool arguments must be a JSON object"}})
    # AutomationBench treats an empty object as its missing-value sentinel.
    args = {key: value for key, value in args.items() if not (isinstance(value, dict) and not value)}
    # Preserve the generated call for scoring, but execute textual null as null.
    args = normalize_nullable_api_fetch_args(name, args)
    function = api_functions.get(name)
    if function is None:
        return json.dumps({"error": {"message": f"Unknown tool: {name}"}})
    try:
        if name == "api_fetch":
            result = function(world=world, **args)
        else:
            result = function(**args)
    except Exception as error:  # Match the benchmark tool boundary: return errors as observations.
        result = json.dumps(
            {"error": {"type": type(error).__name__, "message": str(error)}}
        )
    return result if isinstance(result, str) else json.dumps(result, ensure_ascii=False, default=str)


class AutomationBenchPowerRunner:
    def __init__(
        self,
        *,
        sampler: CompletionSampler,
        world_type: Any,
        api_functions: dict[str, Any],
        tool_schemas: list[dict[str, Any]],
        partial_credit: Any,
        task_completed_correctly: Any,
        system_prompt: str,
        block_size: int = 4,
        mcmc_steps: int = 4,
        alpha: float = 2.0,
        max_steps: int = 50,
        seed: int = 1,
    ) -> None:
        if block_size <= 0 or mcmc_steps < 0 or max_steps <= 0:
            raise ValueError("block_size/max_steps must be positive and mcmc_steps non-negative")
        if not math.isfinite(alpha) or alpha < 1.0:
            raise ValueError("alpha must be finite and >= 1")
        self.sampler = sampler
        self.world_type = world_type
        self.api_functions = api_functions
        self.tool_schemas = tool_schemas
        self.partial_credit = partial_credit
        self.task_completed_correctly = task_completed_correctly
        self.system_prompt = system_prompt
        self.block_size = block_size
        self.mcmc_steps = mcmc_steps
        self.alpha = alpha
        self.max_steps = max_steps
        # Malformed/stopped text is mapped to an assistant message with no
        # tool calls, as in the official chat-completions client. Incomplete
        # length-truncated output rejects an MH proposal instead of retrying
        # conditionally and silently changing q.
        self.seed = seed

    def _task_seed(self, task_index: int, stage: int, proposal: int, turn: int, retry: int) -> int:
        value = self.seed & 0x7FFFFFFF
        for part in (task_index, stage, proposal, turn, retry):
            value = (value * 1000003 + int(part) * 1009 + 97) & 0x7FFFFFFF
        return value

    def _root_messages(self, row: dict[str, Any]) -> list[dict[str, Any]]:
        return build_root_messages(row.get("prompt", []), self.system_prompt)

    def _new_world(self, info: dict[str, Any]) -> tuple[Any, dict[str, Any], dict[str, Any]]:
        clean_info = copy.deepcopy(info)
        initial = _strip_none_values(clean_info.get("initial_state", {}))
        clean_info["assertions"] = [
            _strip_none_values(assertion) for assertion in clean_info.get("assertions", [])
        ]
        world = self.world_type(**initial)
        world.meta.allowed_services = _compute_allowed_services(
            self.world_type,
            initial, clean_info.get("assertions", []), clean_info.get("zapier_tools", [])
        )
        return world, initial, clean_info

    async def _sample_turn(
        self,
        *,
        root_messages: list[dict[str, Any]],
        prefix_turns: list[TrajectoryTurn],
        world: Any,
        task_index: int,
        stage: int,
        proposal: int,
        turn_index: int,
    ) -> TrajectoryTurn:
        messages = trajectory_messages(root_messages, prefix_turns)
        sample_seed = self._task_seed(task_index, stage, proposal, turn_index, 0)
        sample = await self.sampler.sample(messages, self.tool_schemas, seed=sample_seed)
        if not sample.stopped:
            error = ProtocolError("generation reached its token limit before end-of-turn")
            error.sample = sample  # type: ignore[attr-defined]
            raise error
        if not (
            len(sample.token_ids)
            == len(sample.base_logprobs)
            == len(sample.proposal_logprobs)
        ):
            raise RuntimeError("sampled token IDs and both logprob sequences are misaligned")
        if not all(math.isfinite(value) for value in sample.base_logprobs + sample.proposal_logprobs):
            raise RuntimeError("sample contains nonfinite token logprob")
        try:
            parsed = parse_qwen_tool_response(sample.raw_text, self.tool_schemas)
        except ProtocolError:
            # A completed assistant response with no parseable tool call is a
            # terminal text response under the official AutomationBench client.
            text = sample.raw_text.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
            if text.startswith("<think>"):
                text = text[len("<think>") :].lstrip("\r\n")
            reasoning = None
            if "</think>" in text:
                reasoning, text = text.split("</think>", 1)
                reasoning = reasoning.strip() or None
                text = text.lstrip("\r\n")
            parsed = ParsedTurn(reasoning, text.strip() or None, [])

        assistant_message = build_assistant_message(parsed)
        tool_messages: list[dict[str, Any]] = []
        for call in parsed.tool_calls:
            observation = call_tool(self.api_functions, world, call)
            tool_messages.append({
                "role": "tool",
                "name": call["name"],
                "content": observation,
            })
        terminal = not parsed.tool_calls or turn_index + 1 >= self.max_steps
        checkpoint = clone_world(world)
        return TrajectoryTurn(
            response_text=sample.raw_text,
            token_ids=sample.token_ids,
            base_logprobs=sample.base_logprobs,
            proposal_logprobs=sample.proposal_logprobs,
            assistant_message=assistant_message,
            tool_messages=tool_messages,
            tool_calls=parsed.tool_calls,
            terminal=terminal,
            seed=sample_seed,
            world_after=checkpoint,
            world_sha256=world_fingerprint(checkpoint),
            prompt_tokens=sample.prompt_tokens,
            generation_tokens=sample.generation_tokens,
            model_requests=sample.model_requests,
            proposal_seconds=sample.proposal_seconds,
            scoring_seconds=sample.scoring_seconds,
        )

    async def _sample_suffix(
        self,
        *,
        root_messages: list[dict[str, Any]],
        prefix: list[TrajectoryTurn],
        root_world: Any,
        horizon: int,
        task_index: int,
        stage: int,
        proposal: int,
    ) -> tuple[list[TrajectoryTurn], dict[str, int | float]]:
        messages = trajectory_messages(root_messages, prefix)
        world = clone_world(prefix[-1].world_after if prefix else root_world)
        suffix: list[TrajectoryTurn] = []
        stats: dict[str, int | float] = {
            "model_requests": 0,
            "prompt_tokens": 0,
            "generation_tokens": 0,
            "proposal_seconds": 0.0,
            "scoring_seconds": 0.0,
        }
        needed = max(0, min(horizon - len(prefix), self.max_steps - len(prefix)))
        for offset in range(needed):
            local_prefix = prefix + suffix
            try:
                turn = await self._sample_turn(
                    root_messages=root_messages,
                    prefix_turns=local_prefix,
                    world=world,
                    task_index=task_index,
                    stage=stage,
                    proposal=proposal,
                    turn_index=len(local_prefix),
                )
            except ProtocolError as error:
                error.partial_suffix = suffix  # type: ignore[attr-defined]
                error.suffix_stats = stats  # type: ignore[attr-defined]
                raise
            suffix.append(turn)
            messages.append(copy.deepcopy(turn.assistant_message))
            messages.extend(copy.deepcopy(turn.tool_messages))
            stats["model_requests"] = int(stats["model_requests"]) + turn.model_requests
            stats["prompt_tokens"] = int(stats["prompt_tokens"]) + turn.prompt_tokens
            stats["generation_tokens"] = int(stats["generation_tokens"]) + turn.generation_tokens
            stats["proposal_seconds"] = float(stats["proposal_seconds"]) + turn.proposal_seconds
            stats["scoring_seconds"] = float(stats["scoring_seconds"]) + turn.scoring_seconds
            if turn.terminal:
                break
            world = clone_world(turn.world_after)
        return suffix, stats

    def _emit(self, event_path: Any, event: dict[str, Any]) -> None:
        event_path.parent.mkdir(parents=True, exist_ok=True)
        with event_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")

    async def run_task(
        self,
        row: dict[str, Any],
        *,
        task_index: int,
        trace_path: Any,
        event_path: Any,
    ) -> dict[str, Any]:
        from datetime import datetime, timezone

        started = time.monotonic()
        started_at = datetime.now(timezone.utc).isoformat()
        info = row.get("info", {})
        if isinstance(info, str):
            info = json.loads(info)
        info = copy.deepcopy(info)
        task_name = str(info.get("task_name") or row.get("task") or row.get("example_id"))
        root_messages = self._root_messages(row)
        root_world, initial_state, info = self._new_world(info)
        current = MCMCState([])
        stage_records: list[dict[str, Any]] = []
        proposal_records: list[dict[str, Any]] = []
        total_stats: dict[str, int | float] = {
            "model_requests": 0,
            "prompt_tokens": 0,
            "generation_tokens": 0,
            "proposal_seconds": 0.0,
            "scoring_seconds": 0.0,
        }
        proposal_id = 0
        stage_number = 0
        try:
            rng = random.Random(self._task_seed(task_index, 0, 0, 0, 0))
            for horizon in range(self.block_size, self.max_steps + self.block_size, self.block_size):
                horizon = min(horizon, self.max_steps)
                if current.terminal or len(current.turns) >= self.max_steps:
                    break
                stage_number += 1
                stage_started = time.monotonic()
                extension, extension_stats = await self._sample_suffix(
                    root_messages=root_messages,
                    prefix=current.turns,
                    root_world=root_world,
                    horizon=horizon,
                    task_index=task_index,
                    stage=stage_number,
                    proposal=0,
                )
                current = MCMCState(current.turns + extension)
                for key in total_stats:
                    total_stats[key] = total_stats[key] + extension_stats[key]
                stage_accepts = 0
                stage_attempts = 0
                for mcmc_index in range(self.mcmc_steps):
                    if not current.turns:
                        break
                    stage_attempts += 1
                    proposal_id += 1
                    cut = rng.randrange(len(current.turns))
                    prefix = current.turns[:cut]
                    try:
                        suffix, proposal_stats = await self._sample_suffix(
                            root_messages=root_messages,
                            prefix=prefix,
                            root_world=root_world,
                            horizon=horizon,
                            task_index=task_index,
                            stage=stage_number,
                            proposal=proposal_id,
                        )
                    except ProtocolError as error:
                        partial_suffix = getattr(error, "partial_suffix", [])
                        proposal_stats = getattr(error, "suffix_stats", {})
                        failed_sample = getattr(error, "sample", None)
                        for key in total_stats:
                            total_stats[key] = total_stats[key] + proposal_stats.get(key, 0)
                        failed_stats = {
                            "model_requests": getattr(failed_sample, "model_requests", 0),
                            "prompt_tokens": getattr(failed_sample, "prompt_tokens", 0),
                            "generation_tokens": getattr(failed_sample, "generation_tokens", 0),
                            "proposal_seconds": getattr(failed_sample, "proposal_seconds", 0.0),
                            "scoring_seconds": getattr(failed_sample, "scoring_seconds", 0.0),
                        }
                        for key in total_stats:
                            total_stats[key] = total_stats[key] + failed_stats[key]
                        reject_record = {
                            "stage": stage_number,
                            "horizon_turns": horizon,
                            "proposal": proposal_id,
                            "mcmc_index": mcmc_index,
                            "cut_turn": cut,
                            "current_turns": len(current.turns),
                            "proposed_turns": len(prefix) + len(partial_suffix),
                            "log_acceptance_ratio": None,
                            "accepted": False,
                            "rejected_reason": str(error),
                            "partial_suffix": [turn.trace_record() for turn in partial_suffix],
                            "incomplete_sample": (
                                {
                                    "seed": self._task_seed(
                                        task_index,
                                        stage_number,
                                        proposal_id,
                                        len(prefix) + len(partial_suffix),
                                        0,
                                    ),
                                    "token_count": len(failed_sample.token_ids),
                                    "base_logprob_sum": sum(failed_sample.base_logprobs),
                                    "proposal_logprob_sum": sum(failed_sample.proposal_logprobs),
                                    "response_text": failed_sample.raw_text,
                                }
                                if failed_sample is not None
                                else None
                            ),
                        }
                        proposal_records.append(reject_record)
                        self._emit(event_path, {"event": "proposal", **reject_record})
                        continue
                    proposed = MCMCState(prefix + suffix)
                    for key in total_stats:
                        total_stats[key] = total_stats[key] + proposal_stats[key]
                    ratio = log_acceptance_ratio(current, proposed, self.alpha)
                    log_uniform = math.log(max(rng.random(), 1e-300))
                    accepted = bool(proposed.turns) and log_uniform < min(0.0, ratio)
                    proposal_record = {
                        "stage": stage_number,
                        "horizon_turns": horizon,
                        "proposal": proposal_id,
                        "mcmc_index": mcmc_index,
                        "cut_turn": cut,
                        "current_turns": len(current.turns),
                        "proposed_turns": len(proposed.turns),
                        "current_base_score": current.base_score,
                        "proposed_base_score": proposed.base_score,
                        "current_proposal_score": current.proposal_score,
                        "proposed_proposal_score": proposed.proposal_score,
                        "alpha": self.alpha,
                        "log_acceptance_ratio": ratio,
                        "log_uniform": log_uniform,
                        "accepted": accepted,
                        "proposed_suffix": [turn.trace_record() for turn in suffix],
                    }
                    proposal_records.append(proposal_record)
                    self._emit(event_path, {"event": "proposal", **proposal_record})
                    if accepted:
                        current = proposed
                        stage_accepts += 1
                stage_record = {
                    "stage": stage_number,
                    "horizon_turns": horizon,
                    "trajectory_turns": len(current.turns),
                    "terminal": current.terminal,
                    "mcmc_attempts": stage_attempts,
                    "mcmc_acceptances": stage_accepts,
                    "acceptance_rate": stage_accepts / stage_attempts if stage_attempts else None,
                    "base_logprob": current.base_score,
                    "proposal_logprob": current.proposal_score,
                    "log_target_over_proposal": self.alpha * current.base_score - current.proposal_score,
                    "duration_seconds": time.monotonic() - stage_started,
                }
                stage_records.append(stage_record)
                self._emit(event_path, {"event": "stage", **stage_record})
                if current.terminal:
                    break

            final_world = clone_world(current.turns[-1].world_after if current.turns else root_world)
            score_state = {
                "info": info,
                "initial_state": initial_state,
                "world": final_world,
            }
            reward = float(self.partial_credit(score_state))
            passed = bool(self.task_completed_correctly(score_state))
            assertions = score_state.get("_assertion_results", [])
            scored_assertions = [item for item in assertions if not item.get("excluded", False)]
            trace_path.parent.mkdir(parents=True, exist_ok=True)
            trace_payload = {
                "task_name": task_name,
                "sampling": {
                    "algorithm": "trajectory_suffix_power_mh",
                    "block_unit": "agent_action_turn",
                    "block_size": self.block_size,
                    "mcmc_steps": self.mcmc_steps,
                    "alpha": self.alpha,
                    "target": "p(token_sequence | exact_environment_prefix)^alpha",
                    "proposal": "q_T(token_sequence | exact_environment_prefix)",
                    "proposal_temperature": getattr(self.sampler, "proposal_temperature", None),
                    "environment_restore": "deepcopy_worldstate_checkpoint",
                    "replay_previous_actions": False,
                },
                "root_messages": root_messages,
                "selected_turns": [turn.trace_record() for turn in current.turns],
                "stages": stage_records,
                "proposals": proposal_records,
                "final_world_sha256": world_fingerprint(final_world),
                "final_world": final_world.model_dump(mode="json") if hasattr(final_world, "model_dump") else str(final_world),
            }
            trace_path.write_text(json.dumps(trace_payload, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
            finished_at = datetime.now(timezone.utc).isoformat()
            return {
                "id": int(row.get("_dataset_index", task_index)) + 1,
                "example_id": row.get("example_id"),
                "name": task_name,
                "score": reward,
                "passed": passed,
                "assertions_total": len(scored_assertions),
                "assertions_passed": sum(bool(item.get("passed")) for item in scored_assertions),
                "status": "success",
                "steps": len(current.turns),
                "num_model_calls": int(total_stats["model_requests"]),
                "num_tool_calls": sum(len(turn.tool_calls) for turn in current.turns),
                "input_tokens": int(total_stats["prompt_tokens"]),
                "output_tokens": int(total_stats["generation_tokens"]),
                "proposal_seconds": round(float(total_stats["proposal_seconds"]), 3),
                "base_scoring_seconds": round(float(total_stats["scoring_seconds"]), 3),
                "duration_seconds": round(time.monotonic() - started, 3),
                "sampling_stages": len(stage_records),
                "mcmc_attempts": sum(int(item["mcmc_attempts"]) for item in stage_records),
                "mcmc_acceptances": sum(int(item["mcmc_acceptances"]) for item in stage_records),
                "trajectory_terminal": current.terminal,
                "trajectory_file": str(trace_path),
                "started_at": started_at,
                "finished_at": finished_at,
            }
        except Exception as error:
            return {
                "id": int(row.get("_dataset_index", task_index)) + 1,
                "example_id": row.get("example_id"),
                "name": task_name,
                "score": 0.0,
                "passed": False,
                "status": "error",
                "error": f"{type(error).__name__}: {error}",
                "duration_seconds": round(time.monotonic() - started, 3),
                "started_at": started_at,
                "sampling_stages": len(stage_records),
                "mcmc_attempts": sum(int(item["mcmc_attempts"]) for item in stage_records),
                "trajectory_file": None,
            }


def aggregate_power_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    scores = [float(item.get("score", 0.0) or 0.0) for item in results]
    names: dict[str, list[float]] = {}
    for item in results:
        domain = str(item.get("name", "unknown")).split(".", 1)[0]
        names.setdefault(domain, []).append(float(item.get("score", 0.0) or 0.0))
    return {
        "avg_score": sum(scores) / len(scores) if scores else 0.0,
        "pass_rate": sum(bool(item.get("passed")) for item in results) / len(results) if results else 0.0,
        "passed_count": sum(bool(item.get("passed")) for item in results),
        "failed_count": sum(not bool(item.get("passed")) for item in results),
        "total_tasks": len(results),
        "tasks_with_errors": sum(item.get("status") != "success" for item in results),
        "domain_avg_score": {
            domain: sum(values) / len(values) for domain, values in sorted(names.items())
        },
        "total_input_tokens": sum(int(item.get("input_tokens", 0) or 0) for item in results),
        "total_output_tokens": sum(int(item.get("output_tokens", 0) or 0) for item in results),
        "total_tool_calls": sum(int(item.get("num_tool_calls", 0) or 0) for item in results),
        "total_model_calls": sum(int(item.get("num_model_calls", 0) or 0) for item in results),
        "total_duration_seconds": round(sum(float(item.get("duration_seconds", 0) or 0) for item in results), 3),
    }
