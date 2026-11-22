#!/usr/bin/env python3
"""Run the official AutomationBench baseline with matched nullable API arguments."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path


BENCHMARK_ROOT = Path(
    "/cpfs01/pnx/co-harness/HarnessForge/external/automationbench-v1.0.6"
)
POWER_AGENT_ROOT = Path(__file__).resolve().parents[1]


def install_nullable_api_args_normalization() -> None:
    from automationbench.runner import AutomationBenchEnv
    from power_agent.automationbench_power import normalize_nullable_api_fetch_args

    original = AutomationBenchEnv.update_tool_args

    def update_tool_args(self, tool_name, tool_args, messages, state, **kwargs):
        args = original(self, tool_name, tool_args, messages, state, **kwargs)
        return normalize_nullable_api_fetch_args(tool_name, args)

    AutomationBenchEnv.update_tool_args = update_tool_args


def install_progress_export(output: Path) -> None:
    from automationbench.scripts import eval as benchmark_eval

    original = benchmark_eval._build_progress_callbacks
    progress_path = output.with_suffix(".progress.json")

    def build_progress_callbacks():
        on_start, on_progress = original()

        def save_progress(all_outputs, new_outputs, new_metadata):
            on_progress(all_outputs, new_outputs, new_metadata)
            tasks = []
            for item in all_outputs:
                metrics = item.get("metrics") or {}
                score = float(item.get("reward", 0.0))
                passed = metrics.get("task_completed_correctly")
                tasks.append({
                    "name": benchmark_eval._task_name(item),
                    "example_id": item.get("example_id"),
                    "score": score,
                    "passed": bool(passed) if passed is not None else score == 1.0,
                })
            temporary = progress_path.with_name(f".{progress_path.name}.{os.getpid()}.tmp")
            temporary.write_text(json.dumps({"tasks": tasks}, ensure_ascii=False), encoding="utf-8")
            temporary.replace(progress_path)

        return on_start, save_progress

    benchmark_eval._build_progress_callbacks = build_progress_callbacks


def main() -> None:
    sys.path.insert(0, str(POWER_AGENT_ROOT))
    sys.path.insert(0, str(BENCHMARK_ROOT))
    install_nullable_api_args_normalization()
    if "--export-json" in sys.argv:
        install_progress_export(Path(sys.argv[sys.argv.index("--export-json") + 1]))
    from automationbench.scripts.eval import main as benchmark_main

    benchmark_main()
    if "--export-json" in sys.argv:
        output = Path(sys.argv[sys.argv.index("--export-json") + 1])
        if output.is_file():
            result = json.loads(output.read_text(encoding="utf-8"))
            result.setdefault("meta", {})["tool_argument_normalization"] = (
                "api_fetch nullable params/body: exact textual null or None -> JSON null"
            )
            temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")
            temporary.write_text(json.dumps(result, ensure_ascii=False) + "\n", encoding="utf-8")
            temporary.replace(output)


if __name__ == "__main__":
    main()
