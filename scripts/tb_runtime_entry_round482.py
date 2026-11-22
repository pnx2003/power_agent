"""Add benchmark environment dependencies after the isolated runtime packages."""
import runpy,sys
from pathlib import Path
ROOT=Path('/cpfs01/pnx/power_agent')
sys.path.extend([str(ROOT/'artifacts/clawarena_team_env_round305/lib/python3.12/site-packages'),'/cpfs01/pnx/miniconda3/envs/tb2.1/lib/python3.12/site-packages'])
entry=sys.argv.pop(1);sys.argv[0]=entry;runpy.run_path(entry,run_name='__main__')
