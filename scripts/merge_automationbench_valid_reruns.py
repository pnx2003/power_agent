"""Merge valid AutomationBench reruns over an earlier scored run."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from power_agent.automationbench_power import aggregate_power_results


def load_run(path: Path) -> dict:
    return json.loads((path / "power-scored.json").read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--rerun", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    original = args.original.resolve()
    reruns = [path.resolve() for path in args.rerun]
    output = args.output.resolve()
    if output.exists():
        parser.error(f"output already exists: {output}")

    original_data = load_run(original)
    original_tasks = {task["name"]: task for task in original_data["tasks"]}
    if len(original_tasks) != len(original_data["tasks"]):
        parser.error("original contains duplicate task names")

    rerun_tasks: dict[str, tuple[dict, Path]] = {}
    rerun_data: dict[Path, dict] = {}
    for directory in reruns:
        data = load_run(directory)
        rerun_data[directory] = data
        for task in data["tasks"]:
            name = task["name"]
            if name in rerun_tasks:
                parser.error(f"duplicate rerun task: {name}")
            if name not in original_tasks:
                parser.error(f"rerun task absent from original: {name}")
            old = original_tasks[name]
            if (task["id"], task.get("example_id")) != (old["id"], old.get("example_id")):
                parser.error(f"task identity mismatch: {name}")
            rerun_tasks[name] = (task, directory)

    chosen: list[tuple[dict, Path, str]] = []
    invalid_reruns: list[dict] = []
    for name, old in original_tasks.items():
        candidate = rerun_tasks.get(name)
        if candidate and candidate[0].get("status") == "success":
            chosen.append((candidate[0], candidate[1], "valid_rerun"))
        else:
            chosen.append((old, original, "original"))
            if candidate:
                invalid_reruns.append({
                    "id": old["id"], "name": name,
                    "status": candidate[0].get("status"),
                    "source": str(candidate[1]),
                })

    # Verify every selected artifact before creating the destination.
    for task, source, _ in chosen:
        stem = f"{int(task['id']):04d}"
        for folder, suffix in (("tasks", ".json"), ("traces", ".json"), ("events", ".jsonl")):
            if not (source / folder / f"{stem}{suffix}").is_file():
                parser.error(f"missing selected artifact: {source / folder / (stem + suffix)}")

    for folder in ("tasks", "traces", "events"):
        (output / folder).mkdir(parents=True, exist_ok=True)
    shutil.copy2(original / "automationbench-api-index.txt", output / "automationbench-api-index.txt")

    merged_tasks: list[dict] = []
    selections: list[dict] = []
    for task, source, reason in sorted(chosen, key=lambda item: int(item[0]["id"])):
        stem = f"{int(task['id']):04d}"
        for folder, suffix in (("traces", ".json"), ("events", ".jsonl")):
            shutil.copy2(source / folder / f"{stem}{suffix}", output / folder / f"{stem}{suffix}")
        selected = dict(task)
        selected["trajectory_file"] = str(output / "traces" / f"{stem}.json")
        (output / "tasks" / f"{stem}.json").write_text(
            json.dumps(selected, indent=2) + "\n", encoding="utf-8"
        )
        merged_tasks.append(selected)
        selections.append({"id": task["id"], "name": task["name"], "source": str(source), "selection": reason})

    sources = [original, *reruns]
    provenance = {
        "selection_rule": "Use status=success rerun for matching task; otherwise retain original.",
        "original": str(original),
        "reruns": [str(path) for path in reruns],
        "source_sha256": {str(path): sha256(path / "power-scored.json") for path in sources},
        "invalid_reruns_retained_from_original": invalid_reruns,
        "selections": selections,
        "note": "Post-hoc mixed-configuration artifact, not a single fixed-configuration benchmark run.",
    }
    metadata = dict(original_data["meta"])
    metadata.update({
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "total_tasks": len(merged_tasks),
        "sampling": {
            "mixed_configurations": True,
            "source_sampling": {
                str(original): original_data["meta"].get("sampling"),
                **{str(path): rerun_data[path]["meta"].get("sampling") for path in reruns},
            },
        },
        "merged_provenance_file": str(output / "selection_manifest.json"),
    })
    for field in ("api_base", "max_concurrent", "duration_seconds", "seed"):
        metadata.pop(field, None)

    merged = {
        "meta": metadata,
        "summary": aggregate_power_results(merged_tasks),
        "tasks": merged_tasks,
        "usage_by_task": {
            task["name"]: {
                "input_tokens": int(task.get("input_tokens", 0) or 0),
                "output_tokens": int(task.get("output_tokens", 0) or 0),
                "model_calls": int(task.get("num_model_calls", 0) or 0),
                "tool_calls": int(task.get("num_tool_calls", 0) or 0),
            }
            for task in merged_tasks
        },
    }
    (output / "power-scored.json").write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
    (output / "selection_manifest.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(output), "total": len(merged_tasks),
        "replaced": sum(reason == "valid_rerun" for _, _, reason in chosen),
        "invalid_reruns_retained": len(invalid_reruns),
        "avg_score": merged["summary"]["avg_score"],
        "passed_count": merged["summary"]["passed_count"],
    }, indent=2))


if __name__ == "__main__":
    main()
