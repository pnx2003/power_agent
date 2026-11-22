"""Start each TerminalBench actor from its registered source snapshot."""
import argparse
import asyncio
import importlib.util
from pathlib import Path
import sys

p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--trial',required=True)
args=p.parse_args()
source=Path(__file__).resolve().parents[1]
root=Path('/cpfs01/pnx/power_agent')
sys.path[:0]=[str(source),str(root),'/cpfs01/pnx/terminal-bench-2-1']
from scripts.terminal_trial_delegate_round606 import adopt as _adopt606
if _adopt606(args.manifest,args.trial):
    raise SystemExit(0)
from power_agent.publication_trace_round186 import install_final_only_publication_dump
install_final_only_publication_dump()
spec=importlib.util.spec_from_file_location('terminal_driver335',source/'scripts/tb21_two_machine_round68.py')
driver=importlib.util.module_from_spec(spec);spec.loader.exec_module(driver)
driver.SOURCE=source;driver.MANIFEST=args.manifest
# Load the proven historical environment for newly starting campaign trials.
import json as _json611
_live_job611 = args.manifest.parent / 'job.json'
if _live_job611.exists() and _json611.loads(_live_job611.read_text()).get('historical_environment_round611'):
    _row611 = next(r for r in _json611.loads(args.manifest.read_text())['rows'] if r['name'] == args.trial)
    _cfgpath611 = Path(_row611['configuration'])
    _cfg611 = _json611.loads(_cfgpath611.read_text())
    _preloaded611 = _cfg611['environment']['kwargs']['image_id'] == 'imgc-0a9mg5mbmb15pawcw'
    _cfg611['environment']['import_path'] = 'power_agent.tb21_historical_environment_round611:' + ('PriorPreloadedEnvironment' if _preloaded611 else 'PriorCachedEnvironment')
    _cfgpath611.write_text(_json611.dumps(_cfg611, indent=2))
asyncio.run(driver.trial(args.trial))
