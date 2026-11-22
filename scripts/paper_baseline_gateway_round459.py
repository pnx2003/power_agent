"""Use the audited, frozen Sentinel lifecycle adapter for fresh evaluations."""
import importlib.util
from pathlib import Path
import runpy
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
path=ROOT/'artifacts/sentinel_audit_round459_20261101/source/sentinel_author_round401.py'
spec=importlib.util.spec_from_file_location('power_agent.sentinel_author_round401',path)
module=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=module
spec.loader.exec_module(module)
runpy.run_path(str(ROOT/'scripts/paper_baseline_gateway_round401.py'),run_name='__main__')
