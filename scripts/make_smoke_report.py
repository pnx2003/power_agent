#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from power_agent.extract import extract_job, write_jsonl


def yes_no(value: bool) -> str:
    return "yes" if value else "no"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("job_dir", type=Path)
    parser.add_argument("--output", type=Path, default=Path("artifacts/smoke_report.md"))
    parser.add_argument("--jsonl", type=Path, default=Path("artifacts/smoke_trajectories.jsonl"))
    args = parser.parse_args()
    records = extract_job(args.job_dir, harbor_version="0.18.0")
    write_jsonl(records, args.jsonl)
    lines = [
        "# Smoke trajectory inspection",
        "",
        f"Raw Harbor job: `{args.job_dir.resolve()}`",
        f"Extracted trials: **{len(records)}**",
        "",
        "| task | attempt | reward | turns | completion tokens by turn | IDs aligned | missing/non-finite logprob | status |",
        "|---|---|---:|---:|---|---|---|---|",
    ]
    for record in records:
        ids_aligned = (
            record.completion_token_ids is not None
            and len(record.completion_token_ids) == record.num_turns
            and all(
                len(ids) == len(logprobs)
                for ids, logprobs in zip(record.completion_token_ids, record.logprobs, strict=True)
            )
        )
        bad_logprob = any(
            value is None or not math.isfinite(float(value))
            for turn in record.logprobs
            for value in turn
        ) or any(not turn for turn in record.logprobs)
        lines.append(
            f"| {record.task_name} | {record.attempt} | {record.reward} | {record.num_turns} | "
            f"{record.per_turn_token_counts} | {yes_no(ids_aligned)} | {yes_no(bad_logprob)} | {record.status} |"
        )
    all_completion_aligned = bool(records) and all(
        record.completion_token_ids is not None
        and len(record.completion_token_ids) == record.num_turns
        and all(
            len(ids) == len(logprobs)
            for ids, logprobs in zip(record.completion_token_ids, record.logprobs, strict=True)
        )
        for record in records
    )
    all_prompt_present = bool(records) and all(
        record.prompt_token_ids is not None for record in records
    )
    all_valid = bool(records) and all(record.status == "complete" for record in records)
    command_count = sum(len(record.commands) for record in records)
    observation_count = sum(len(record.observations) for record in records)
    lines.extend(
        [
            "",
            "## Interface verdict",
            "",
            f"- Prompt token IDs available for every turn: **{yes_no(all_prompt_present)}**",
            f"- Completion token IDs exactly aligned with logprobs: **{yes_no(all_completion_aligned)}**",
            f"- Every extracted trajectory valid: **{yes_no(all_valid)}**",
            f"- Parsed terminal commands: **{command_count}**",
            f"- Terminal observations: **{observation_count}**",
            "- Assistant structure: ATIF agent steps keep parsed `message`, separate `reasoning_content`, "
            "structured `tool_calls` containing terminal keystrokes, and structured observations.",
            "- Command-only token score: **not available**. Harbor/SGLang provide exact full-completion "
            "token alignment, but do not expose a strict parsed-command-to-token span mapping.",
            "",
            "## Schema example",
            "",
            "```json",
            json.dumps(records[0].to_dict() if records else {}, indent=2)[:8000],
            "```",
            "",
        ]
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines), encoding="utf-8")
    print(
        json.dumps(
            {
                "trials": len(records),
                "all_valid": all_valid,
                "prompt_ids": all_prompt_present,
                "completion_alignment": all_completion_aligned,
                "report": str(args.output),
            }
        )
    )
    if not (all_valid and all_prompt_present and all_completion_aligned):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
