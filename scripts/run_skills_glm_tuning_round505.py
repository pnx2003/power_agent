"""Run a missing-only SkillsBench candidate with unchanged official task budgets."""
import argparse,fcntl,json,os,sys
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');sys.path.insert(0,str(R));D=R/'artifacts/glm_joint_tuning_round505_20261103/skills'
def main():
 p=argparse.ArgumentParser();p.add_argument('--job',required=True,type=Path);a=p.parse_args();j=json.loads(a.job.read_text());f=a.job.parent
 for k in list(os.environ):
  if k.lower() in ('http_proxy','https_proxy','all_proxy'):os.environ.pop(k)
 os.environ['GLM145_API_KEY']=json.loads(Path('/cpfs01/pnx/.codex_lhy/glm145_probe_private.json').read_text())['key']
 from scripts import run_paper_baselines_round402 as common
 common.RUN=D;common.PY=R/'.venvs/glm_runtime_round457/bin/python'
 with (f/'coordinator.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  common.write(f/'status.json',dict(phase='running',pid=os.getpid()))
  result=common.gateway(j,f);common.write(f/'status.json',result);common.write(f/'terminal.json',result)
if __name__=='__main__':main()
