"""Use the shared installed author-baseline environment for serial stream resumes."""
from pathlib import Path
from scripts import run_paper_baselines_round402 as runner
from scripts import run_research_supplement_round326 as helper
R=Path('/cpfs01/pnx/power_agent')
runner.PY=R/'.venvs/paper_baselines_round401/bin/python'
helper.PYTHON=R/'artifacts/clawarena_team_env_round305/bin/python'
if __name__=='__main__':runner.main()
