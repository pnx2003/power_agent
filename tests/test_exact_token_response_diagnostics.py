from types import SimpleNamespace

from power_agent.factorial_artifact_mcmc_power import (
    ExactPolicyState,
    ExactTokenTrajectoryPowerMCMC,
    PartialPolicyTurn,
)


def test_selected_partial_diagnostic_reports_boundaries_without_full_text():
    agent = object.__new__(ExactTokenTrajectoryPowerMCMC)
    raw = "<think>" + "reasoning " * 80 + '"commands": []'
    model = SimpleNamespace(tokenizer=SimpleNamespace(decode=lambda ids, **kwargs: raw))
    state = ExactPolicyState(
        turns=[],
        checkpoints=[],
        partial=PartialPolicyTurn("prompt", [1, 2], [-1.0, -1.0], [-1.0, -1.0], 7),
    )

    detail = agent._selected_partial_diagnostic(state, model)

    assert detail["token_count"] == 2
    assert detail["has_think_close"] is False
    assert detail["has_message_end"] is False
    assert detail["has_commands_marker"] is True
    assert detail["head"] == raw[:256]
    assert detail["tail"] == raw[-256:]


def test_invalid_terminal_reasoning_is_logged_but_not_executed():
    agent = object.__new__(ExactTokenTrajectoryPowerMCMC)
    agent._sample_serial = 0
    agent._turn_scores = lambda response: (0.0, 0.0, [-1.0], [-1.0])
    events = []
    agent._event = lambda name, **data: events.append((name, data))
    raw = '<think>```json\n{"commands": []}\n```<|im_end|>'
    response = SimpleNamespace(
        extra={"generation_status": "incomplete_reasoning"},
        content="",
        reasoning_content=raw,
        completion_token_ids=[248046],
    )

    turn = agent._turn_from_response(response, "prompt", 7)

    assert turn.commands == []
    assert len(events) == 1
    name, detail = events[0]
    assert name == "exact_token_invalid_terminal_response"
    assert detail["has_think_close"] is False
    assert detail["has_message_end"] is True
    assert detail["has_commands_marker"] is True
