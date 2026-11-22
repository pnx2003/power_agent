"""Publish complete costs for already running gateways without changing policies."""
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
import time

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(ROOT))
from power_agent.clawarena_costs_round328 import physical_costs

METHOD=ROOT/'artifacts/clawarena_team_method_round325_20261021'
BASE=ROOT/'artifacts/research_supplement_round326_20261021/jobs/01_clawarena_fixed_base_s111'


def main():
    while True:
        for folder in [METHOD,BASE]:
            path=folder/'physical_calls.jsonl'
            records=[json.loads(line) for line in path.open() if line.endswith('\n')] if path.exists() else []
            snapshot=dict(at=datetime.now(timezone.utc).isoformat(),**physical_costs(records),
                source=str(path),scores_unchanged=True,
                note='The already loaded progress controller may still show the old attributed-only count; use this complete journal accounting.')
            temp=folder/'physical_costs_round328.tmp'
            temp.write_text(json.dumps(snapshot,ensure_ascii=False,indent=2)+'\n')
            temp.replace(folder/'physical_costs_round328.json')
        if all((folder/'terminal.json').exists() for folder in [METHOD,BASE]):break
        time.sleep(30)


if __name__=='__main__':main()
