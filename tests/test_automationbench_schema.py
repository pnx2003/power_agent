from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.run_automationbench_power import api_tool_schemas


def test_schema_comes_from_official_runner_without_rewriting(monkeypatch, tmp_path):
    schemas = [{
        "type": "function",
        "function": {
            "name": "api_search",
            "description": "Official endpoint search description",
            "parameters": {
                "type": "object",
                "properties": {"top_k": {"type": "integer", "default": 5}},
                "required": ["top_k"],
                "additionalProperties": False,
            },
        },
    }]
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(command, 0, json.dumps(schemas), "")

    monkeypatch.setenv("AUTOMATIONBENCH_OFFICIAL_PYTHON", sys.executable)
    monkeypatch.setattr(subprocess, "run", run)
    assert api_tool_schemas(tmp_path, {"api_search": object()}) == schemas
    assert calls[0][0][0] == sys.executable
    assert Path(calls[0][0][1]).name == "export_automationbench_api_schemas.py"
    assert calls[0][1]["cwd"] == tmp_path


def test_schema_rejects_tool_registry_mismatch(monkeypatch, tmp_path):
    monkeypatch.setenv("AUTOMATIONBENCH_OFFICIAL_PYTHON", sys.executable)
    monkeypatch.setattr(
        subprocess, "run",
        lambda command, **kwargs: subprocess.CompletedProcess(command, 0, "[]", ""),
    )
    with pytest.raises(ValueError, match="tool set mismatch"):
        api_tool_schemas(tmp_path, {"api_search": object()})
