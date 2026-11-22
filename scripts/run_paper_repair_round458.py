"""Run a fresh corrected paper arm on the six-request baseline lanes."""
import argparse
import fcntl
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
RUN=ROOT/'artifacts/paper_skills_round458_20261101/baseline'


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--job',type=Path,required=True);args=parser.parse_args()
    from scripts import run_paper_baselines_round402 as common
    from scripts import run_research_supplement_round326 as helper
    job=json.loads(args.job.read_text());folder=args.job.parent
    common.RUN=RUN;common.PY=ROOT/'.venvs/paper_baselines_round401/bin/python'
    common.freeze=lambda *a,**k:RUN/'terminal_source'
    helper.PYTHON=ROOT/'artifacts/clawarena_team_env_round305/bin/python'
    # Existing official Claw template and task/worker protocols are retained.
    with (folder/'coordinator.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        common.write(folder/'status.json',dict(phase='running',pid=__import__('os').getpid()))
        try:
            result=(common.terminal if job['benchmark']=='terminalbench' else common.gateway)(job,folder)
            common.write(folder/'status.json',result)
        except Exception as error:
            common.write(folder/'status.json',dict(phase='needs_attention',error=repr(error)))
            raise


if __name__=='__main__':main()
