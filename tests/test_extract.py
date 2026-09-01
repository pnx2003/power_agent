from __future__ import annotations

import json

from power_agent.extract import extract_trial


def test_extract_aligned_trial(tmp_path) -> None:
    trial = tmp_path / "task__attempt"
    (trial / "agent").mkdir(parents=True)
    result = {
        "id": "trajectory-1",
        "task_name": "terminal-bench/example",
        "trial_name": "example__a1",
        "agent_info": {"model_info": {"name": "model"}},
        "agent_result": {"n_input_tokens": 10, "n_output_tokens": 2},
        "verifier_result": {"rewards": {"reward": 1.0}},
        "started_at": "2026-01-01T00:00:00Z",
        "finished_at": "2026-01-01T00:00:02Z",
        "agent_execution": {
            "started_at": "2026-01-01T00:00:00Z",
            "finished_at": "2026-01-01T00:00:01Z",
        },
        "config": {
            "agent": {"kwargs": {"temperature": 1.0, "api_base": "http://localhost/v1", "seed": 7}}
        },
        "exception_info": None,
    }
    trajectory = {
        "steps": [
            {
                "source": "agent",
                "message": "response",
                "reasoning_content": "reason",
                "tool_calls": [{"arguments": {"keystrokes": "pwd\n"}}],
                "observation": {"results": [{"content": "/app"}]},
                "metrics": {
                    "prompt_token_ids": [1, 2, 3],
                    "completion_token_ids": [4, 5],
                    "completion_tokens": 2,
                    "logprobs": [-0.5, -1.0],
                },
            }
        ]
    }
    (trial / "result.json").write_text(json.dumps(result), encoding="utf-8")
    (trial / "agent" / "trajectory.json").write_text(json.dumps(trajectory), encoding="utf-8")
    record = extract_trial(trial, harbor_version="0.18.0")
    assert record.status == "complete"
    assert record.total_logprob == -1.5
    assert record.mean_token_logprob == -0.75
    assert record.turn_score_sum == -0.75
    assert record.completion_token_ids == [[4, 5]]
    assert record.commands == ["pwd\n"]
    assert not record.command_alignment_available


def test_missing_logprob_is_invalid(tmp_path) -> None:
    trial = tmp_path / "bad"
    (trial / "agent").mkdir(parents=True)
    (trial / "result.json").write_text(
        json.dumps({"task_name": "x", "verifier_result": {"rewards": {"reward": 0}}}),
        encoding="utf-8",
    )
    (trial / "agent" / "trajectory.json").write_text(
        json.dumps({"steps": [{"source": "agent", "metrics": {"logprobs": [None]}}]}),
        encoding="utf-8",
    )
    record = extract_trial(trial)
    assert record.status == "invalid"
    assert record.total_logprob is None
