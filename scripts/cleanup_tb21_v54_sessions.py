"""Release sessions belonging to stopped v54 selector-on runners."""

import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from agentbay import AgentBay
from dotenv import load_dotenv
from loguru import logger


ROOT = Path("/cpfs01/pnx/power_agent")
JOBS = (
    ROOT / "jobs/exact-token-trajectory-v54-live-mh4-local-20260922",
    ROOT / "jobs/exact-token-trajectory-v54-live-mh4-remote-147-20260922",
)
REPORT = ROOT / "logs/tb21_v54_stopped_sessions.json"


def main() -> None:
    load_dotenv("/cpfs01/pnx/terminal-bench-2-1/pnx/.env")
    logger.remove()
    targets = []
    for job in JOBS:
        for log in job.glob("*__*/trial.log"):
            contents = log.read_text(errors="replace")
            if "[agentbay] session deleted" in contents:
                continue
            session_ids = re.findall(r"\[agentbay\] session=(s-[a-z0-9]+)", contents)
            if session_ids:
                targets.append({"trial": str(log.parent), "session_id": session_ids[-1]})

    def remove(row):
        client = AgentBay()
        found = client.get(row["session_id"])
        if not found.success:
            return {**row, "deleted": False, "lookup_error": found.error_message}
        result = client.delete(found.session)
        return {**row, "deleted": result.success, "error": result.error_message}

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(remove, targets))
    REPORT.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps({
        "targets": len(results),
        "deleted": sum(row["deleted"] for row in results),
        "failed": sum(not row["deleted"] for row in results),
    }))


if __name__ == "__main__":
    main()
