import argparse,json,fcntl,os,sys
from pathlib import Path
ROOT=Path('/cpfs01/pnx/power_agent');sys.path.insert(0,str(ROOT));RUN=ROOT/'artifacts/sentry_tb_repair_round476_20261101'
def main():
 p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True);a=p.parse_args()
 from scripts import run_paper_baselines_round402 as common
 common.RUN=RUN;common.PY=ROOT/'artifacts/qwen35_resume_round482_20261102/tb_python';common.freeze=lambda *args,**kwargs:RUN/'terminal_source'
 folder=a.job.parent;job=json.loads(a.job.read_text())
 with (folder/'coordinator.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);common.write(folder/'status.json',dict(phase='running',pid=os.getpid()))
  result=common.terminal(job,folder);common.write(folder/'status.json',result)
if __name__=='__main__':main()
