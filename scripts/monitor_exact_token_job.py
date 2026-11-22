"""Audit an exact-token trajectory job without inspecting task answers."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path


FATAL_EVENTS = {
    "checkpoint_deferred",
    "state_probe_failed",
    "unrestorable_turn",
}


def audit(job_dir: Path, stale_seconds: float) -> dict:
    counts = Counter()
    fatal = []
    newest_event = 0.0
    trials = 0
    for event_path in job_dir.glob("*/agent/cumulative_mcmc_events.jsonl"):
        trials += 1
        newest_event = max(newest_event, event_path.stat().st_mtime)
        with event_path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                try:
                    event = json.loads(line)
                except json.JSONDecodeError as error:
                    fatal.append({
                        "trial": event_path.parents[1].name,
                        "line": line_number,
                        "event": "invalid_json",
                        "message": str(error),
                    })
                    continue
                name = str(event.get("event", "unknown"))
                counts[name] += 1
                if name in FATAL_EVENTS:
                    fatal.append({
                        "trial": event_path.parents[1].name,
                        "line": line_number,
                        "event": name,
                        "reason": event.get("reason"),
                    })
    result_path = job_dir / "result.json"
    result = json.loads(result_path.read_text()) if result_path.exists() else {}
    running = int(result.get("stats", {}).get("n_running_trials", 0) or 0)
    stale_for = time.time() - newest_event if newest_event else None
    stalled = bool(running and stale_for is not None and stale_for > stale_seconds)
    return {
        "job": str(job_dir),
        "trials_with_events": trials,
        "stats": result.get("stats", {}),
        "events": dict(sorted(counts.items())),
        "fatal_events": fatal,
        "newest_event_age_sec": stale_for,
        "stalled": stalled,
        "healthy": not fatal and not stalled,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("job_dir", type=Path)
    parser.add_argument("--interval-sec", type=float, default=3_600)
    parser.add_argument("--stale-sec", type=float, default=3_900)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    while True:
        report = audit(args.job_dir, args.stale_sec)
        print(json.dumps(report, ensure_ascii=True), flush=True)
        if args.once or not report["stats"].get("n_running_trials", 0):
            return
        time.sleep(args.interval_sec)


if __name__ == "__main__":
    main()
