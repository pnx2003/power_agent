"""Wait for actual repaired offline startup; never stop or retry a benchmark."""
import json
from pathlib import Path
import time
from scripts.diagnose_live_skills_pulls import ROOT,alive
from scripts.observe_skills_offline_refill import main as inspect

def main():
    deadline=time.monotonic()+1800
    while True:
        manifest=json.loads((ROOT/'artifacts/v83_skillsbench_launch_20261011.json').read_text());cell=next(c for c in manifest['cells'] if c['task']=='bike-rebalance')
        text=Path(cell['log']).read_text(errors='replace')
        restored='[skills-prepare-network] original no-network policy restored before actor startup' in text
        actor=bool(list(Path(cell['job']).glob('*/agent/cumulative_mcmc_events.jsonl')))
        if restored and actor or not alive(cell.get('pid')) or time.monotonic()>=deadline:
            inspect();return
        time.sleep(30)

if __name__=='__main__':main()
