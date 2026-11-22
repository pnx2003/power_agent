import json
from pathlib import Path

import scripts.consolidate_qwen35_tb21 as merge


def _trial(root: Path, source: str, task: str, reward: float, *, error=None) -> None:
    folder = root / source / f"{task}__trial" / "verifier"
    folder.mkdir(parents=True)
    (folder / "reward.txt").write_text(f"{reward}\n")
    (folder.parent / "result.json").write_text(json.dumps({
        "task_name": f"terminal-bench/{task}",
        "finished_at": "2026-09-28T00:00:00Z",
        "exception_info": error,
        "verifier_result": {"rewards": {"reward": reward}},
    }))


def test_consolidation_keeps_source_precedence_and_only_valid_trials(tmp_path, monkeypatch):
    jobs = tmp_path / "jobs"
    jobs.mkdir()
    monkeypatch.setattr(merge, "JOBS", jobs)
    monkeypatch.setattr(merge, "TRASH", tmp_path / "trash")
    monkeypatch.setattr(merge, "GROUPS", {
        "power": {
            "destination": "merged",
            "sources": ("new", "old"),
            "stopped": ("old",),
        },
    })
    _trial(jobs, "new", "same", 0.0)
    _trial(jobs, "old", "same", 1.0)
    _trial(jobs, "old", "other", 1.0)
    _trial(jobs, "old", "broken", 0.0, error={"exception_type": "failure"})

    manifest = merge.consolidate("power")

    assert manifest["task_count"] == 2
    assert manifest["passed_count"] == 1
    assert {row["task"]: row["source_job"] for row in manifest["selected"]} == {
        "same": "new", "other": "old",
    }
    assert len(list((jobs / "merged").glob("*/result.json"))) == 2


def test_stopped_source_moves_only_after_archive_check(tmp_path, monkeypatch):
    jobs = tmp_path / "jobs"
    jobs.mkdir()
    monkeypatch.setattr(merge, "JOBS", jobs)
    monkeypatch.setattr(merge, "TRASH", tmp_path / "trash")
    monkeypatch.setattr(merge, "GROUPS", {
        "base": {
            "destination": "merged",
            "sources": ("live", "stopped"),
            "stopped": ("stopped",),
        },
    })
    monkeypatch.setattr(merge, "active_job_names", lambda: {"live"})
    _trial(jobs, "live", "running-job-scored", 1.0)
    _trial(jobs, "stopped", "old-job-scored", 0.0)
    merge.consolidate("base")

    assert merge.archive_stopped("base") == ["stopped"]
    assert (jobs / "live").is_dir()
    assert not (jobs / "stopped").exists()
    assert (tmp_path / "trash" / "stopped").is_dir()
    assert merge.valid_result(jobs / "merged" / "old-job-scored__trial" / "result.json") == (
        "old-job-scored", 0.0,
    )
