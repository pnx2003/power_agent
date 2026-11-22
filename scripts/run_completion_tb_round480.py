import argparse,json,fcntl,os,sys
from pathlib import Path
ROOT=Path('/cpfs01/pnx/power_agent');sys.path.insert(0,str(ROOT))
def main():
 p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True);a=p.parse_args();j=json.loads(a.job.read_text());folder=a.job.parent
 from scripts import run_paper_baselines_round402 as common
 from scripts import run_terminal_research_round335 as runner
 from power_agent import experiment_priority_round376 as priority
 from power_agent.recovery_endpoints_round407 import ready_backends
 common.RUN=folder;common.PY=ROOT/'artifacts/qwen35_resume_round482_20261102/tb_python';common.freeze=lambda *a,**k:Path(j['source_snapshot'])
 with (folder/'coordinator.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);common.write(folder/'status.json',dict(phase='running',pid=os.getpid()))
  if j['policy'] in common.CLASSES:result=common.terminal(j,folder)
  else:
   runner.TB_PYTHON=common.PY;runner.ready_states=lambda:ready_backends(j);priority.defer=lambda *a,**k:False
   env=common.environment(j);env['PYTHONPATH']=str(ROOT)
   result=runner.run_job(folder,j,env,{})
  common.write(folder/'status.json',result)
if __name__=='__main__':main()
