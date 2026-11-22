from __future__ import annotations

import math
import asyncio

import pytest

from power_agent.automationbench_power import (
    MCMCState,
    SGLangCompletionSampler,
    TrajectoryTurn,
    build_root_messages,
    call_tool,
    clone_world,
    log_acceptance_ratio,
    normalize_nullable_api_fetch_args,
    parse_qwen_tool_response,
    trajectory_messages,
)


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "api_search",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "top_k": {"type": "integer"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "api_fetch",
            "parameters": {
                "type": "object",
                "properties": {
                    "method": {"type": "string"},
                    "url": {"type": "string"},
                    "params": {"type": "string"},
                    "body": {"type": "string"},
                },
            },
        },
    },
]


def test_sglang_dual_logprobs_scores_generated_tokens_without_second_request():
    sampler = object.__new__(SGLangCompletionSampler)
    sampler.hf_tokenizer = type("Tokenizer", (), {
        "apply_chat_template": lambda self, *args, **kwargs: "prompt",
        "encode": lambda self, text, **kwargs: [1, 2, 3],
        "decode": lambda self, ids, **kwargs: "response",
    })()
    sampler.max_output_tokens = 100
    sampler.context_limit = 1000
    sampler.proposal_temperature = 0.5
    sampler.stop_token_ids = [9]
    sampler.sglang_dual_logprobs = True
    requests = []

    async def generate(payload):
        requests.append(payload)
        return {
            "output_ids": [4, 5],
            "meta_info": {
                "output_token_logprobs": [[-0.1, 4], [-0.2, 5]],
                "output_token_ids_logprobs": [[[-1.0, 4]], [[-2.0, 5]]],
                "finish_reason": {"type": "length"},
                "cached_tokens": 2,
            },
        }

    sampler._post_generate = generate
    sample = asyncio.run(sampler.sample([], [], seed=1, max_new_tokens=2))
    assert sample.proposal_logprobs == [-0.1, -0.2]
    assert sample.base_logprobs == [-1.0, -2.0]
    assert sample.model_requests == len(requests) == 1
    assert requests[0]["token_ids_logprob"] == [-1]
    assert sample.scoring_seconds == 0
    assert sample.cached_prompt_tokens == 2


@pytest.mark.parametrize("newline", ["", "\n", "\r\n"])
def test_qwen_parameter_values_accept_inline_and_multiline(newline):
    text = (
        "<tool_call><function=api_search>"
        f"<parameter=query>{newline}Salesforce contacts{newline}</parameter>"
        f"<parameter=top_k>{newline}3{newline}</parameter>"
        "</function></tool_call><|im_end|>"
    )
    parsed = parse_qwen_tool_response(text, TOOLS)
    assert parsed.tool_calls == [{"name": "api_search", "arguments": {
        "query": "Salesforce contacts", "top_k": 3}}]


def test_root_messages_reuses_benchmark_system_prompt_without_duplication():
    messages = build_root_messages(
        [
            {"role": "system", "content": "benchmark system"},
            {"role": "user", "content": "task"},
        ],
        "fallback system",
    )
    assert messages == [
        {"role": "system", "content": "benchmark system"},
        {"role": "user", "content": "task"},
    ]


def make_turn(world, *, base, proposal, name="api_search"):
    return TrajectoryTurn(
        response_text="sample",
        token_ids=[1, 2],
        base_logprobs=base,
        proposal_logprobs=proposal,
        assistant_message={
            "role": "assistant",
            "tool_calls": [{"type": "function", "function": {"name": name, "arguments": {}}}],
        },
        tool_messages=[{"role": "tool", "name": name, "content": "ok"}],
        tool_calls=[{"name": name, "arguments": {}}],
        terminal=False,
        seed=1,
        world_after=world,
    )


def test_parses_qwen_reasoning_and_multiple_tool_calls():
    text = (
        "reason through this</think>\n\n"
        "<tool_call>\n<function=api_search>\n"
        "<parameter=query>\nSalesforce contacts\n</parameter>\n"
        "<parameter=top_k>\n3\n</parameter>\n"
        "</function>\n</tool_call>\n"
        "<tool_call>\n<function=api_fetch>\n"
        "<parameter=method>\nGET\n</parameter>\n"
        "<parameter=url>\nhttps://example.test/contacts\n</parameter>\n"
        "<parameter=params>\n{\"limit\":2}\n</parameter>\n"
        "</function>\n</tool_call><|im_end|>"
    )
    parsed = parse_qwen_tool_response(text, TOOLS)
    assert parsed.reasoning == "reason through this"
    assert parsed.content is None
    assert parsed.tool_calls == [
        {"name": "api_search", "arguments": {"query": "Salesforce contacts", "top_k": 3}},
        {
            "name": "api_fetch",
            "arguments": {
                "method": "GET",
                "url": "https://example.test/contacts",
                "params": '{"limit":2}',
            },
        },
    ]


def test_plain_assistant_message_is_terminal_text():
    parsed = parse_qwen_tool_response("<think>done</think>All requested updates are complete.<|im_end|>", TOOLS)
    assert parsed.reasoning == "done"
    assert parsed.content == "All requested updates are complete."
    assert parsed.tool_calls == []


def test_mh_ratio_accounts_for_target_proposal_and_uniform_cut_terms():
    current = MCMCState(
        [
            make_turn({}, base=[-1.0, -2.0], proposal=[-0.2, -0.3]),
            make_turn({}, base=[-3.0], proposal=[-0.4]),
        ]
    )
    proposed = MCMCState(
        [
            make_turn({}, base=[-1.0, -1.0], proposal=[-0.1, -0.2]),
        ]
    )
    expected = 2.0 * (proposed.base_score - current.base_score)
    expected += current.proposal_score - proposed.proposal_score
    expected += math.log(2) - math.log(1)
    assert log_acceptance_ratio(current, proposed, 2.0) == pytest.approx(expected)


def test_world_checkpoint_is_deep_and_prefix_messages_do_not_alias():
    live = {"contacts": [{"id": "c1", "phone": "111"}]}
    checkpoint = clone_world(live)
    turn = make_turn(checkpoint, base=[-1.0], proposal=[-0.5])
    checkpoint["contacts"][0]["phone"] = "222"
    assert live["contacts"][0]["phone"] == "111"

    root = [{"role": "user", "content": "update the contact"}]
    messages = trajectory_messages(root, [turn])
    messages[-1]["content"] = "changed copy"
    assert turn.tool_messages[0]["content"] == "ok"
    assert root == [{"role": "user", "content": "update the contact"}]


@pytest.mark.parametrize("sentinel", ["null", "None"])
def test_api_fetch_executes_text_null_as_null_without_mutating_generated_call(sentinel):
    captured = []

    def api_fetch(*, world, method, url, params=None, body=None):
        captured.append((world, method, url, params, body))
        return "ok"

    call = {"name": "api_fetch", "arguments": {
        "method": "GET", "url": "https://example.test/items",
        "params": sentinel, "body": sentinel,
    }}
    assert call_tool({"api_fetch": api_fetch}, {}, call) == "ok"
    assert captured == [({}, "GET", "https://example.test/items", None, None)]
    assert call["arguments"]["params"] == sentinel
    assert call["arguments"]["body"] == sentinel


def test_api_fetch_preserves_non_nullable_and_real_json_strings():
    captured = []

    def api_fetch(*, world, method, url, params=None, body=None):
        captured.append((url, params, body))
        return "ok"

    call = {"name": "api_fetch", "arguments": {
        "method": "POST", "url": "https://example.test/items",
        "params": '{"q": "None"}', "body": '{"text": "None"}',
    }}
    assert call_tool({"api_fetch": api_fetch}, {}, call) == "ok"
    assert captured == [("https://example.test/items", '{"q": "None"}', '{"text": "None"}')]


def test_nullable_argument_normalization_is_shared_and_scoped():
    args = {"params": "null", "body": "None", "query": "None"}
    assert normalize_nullable_api_fetch_args("api_fetch", args) == {
        "params": None, "body": None, "query": "None",
    }
    assert normalize_nullable_api_fetch_args("api_search", args) is args
    assert args["params"] == "null"
