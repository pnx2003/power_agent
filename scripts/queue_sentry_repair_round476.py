import json,subprocess,time,fcntl
from pathlib import Path
from scripts.queue_skills_tuning_round416 import read,write,environment
ROOT=Path('/cpfs01/pnx/power_agent');RUN=ROOT/'artifacts/sentry_tb_repair_round476_20261101';PY=ROOT/'.venvs/paper_baselines_round401/bin/python'
def launch(job):
 with (RUN/(job['name']+'.log')).open('a') as log:return subprocess.Popen([str(PY),'-u',str(ROOT/'scripts/run_sentry_repair_round476.py'),'--job',job['spec']],cwd=ROOT,env=environment(),stdin=subprocess.DEVNULL,stdout=log,stderr=log)
def main():
 with (RUN/'queue.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);reg=read(RUN/'registration.json');smoke=next(j for j in reg['jobs'] if j['kind']=='smoke');child=launch(smoke)
  while child.poll() is None:
   write(RUN/'status.json',dict(at=time.time(),phase='official_smoke',active={smoke['name']:child.pid}));time.sleep(10)
  scores=read(Path(smoke['folder'])/'terminal_scores.json');complete=False;rescues=0
  for item in read(Path(smoke['folder'])/'terminal_manifest.json').get('rows',[]):
   folder=Path(item['outcome']).parent/'agent';p=folder/'cumulative_mcmc_events.jsonl'
   if p.exists():
    for line in p.open():
     x=json.loads(line)
     if x.get('event')=='publication_completed' and x.get('complete') and x.get('published_turns',0)>=2:complete=True
   p=folder/'sentry_paper_round400.jsonl'
   if p.exists():
    for line in p.open():
     x=json.loads(line);rescues+=x.get('event',{}).get('type')=='rescue_injected'
  passed=bool(scores.get('valid')==1 and complete and read(RUN/'unit_validation.json')['passed'])
  write(RUN/'validation.json',dict(at=time.time(),passed=passed,smoke_valid=scores.get('valid',0),smoke_reward=scores.get('scores'),publication_complete=complete,observed_soft_rescues=rescues))
  if not passed:write(RUN/'status.json',dict(at=time.time(),phase='validation_failed',active={}));return
  children={j['name']:launch(j) for j in reg['jobs'] if j['kind']=='full'}
  while children:
   for name,c in list(children.items()):
    if c.poll() is not None:del children[name]
   write(RUN/'status.json',dict(at=time.time(),phase='full' if children else 'finished',active={k:c.pid for k,c in children.items()}));time.sleep(10)
if __name__=='__main__':main()
