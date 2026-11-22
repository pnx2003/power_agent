"""Supply additional fixed full seeds if registered replications finish early."""
import json,os,sys,time,socket
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');sys.path.insert(0,str(R))
from scripts.queue_six_nodes_fifteen_hours_round540 import D,read,write,launch
from scripts.assess_automation_tuning_round493 import outcomes
def main():
 for k in list(os.environ):
  if k.lower() in ('http_proxy','https_proxy','all_proxy'):os.environ.pop(k)
 reg=read(D/'registration.json');end=reg['deadline_epoch'];children={};extra=[];seeds={'qwen35':555,'qwen36':555}
 env=dict(os.environ,PYTHONPATH=str(R),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',AGENTBAY_LOG_LEVEL='CRITICAL')
 while time.time()<end:
  for tag in ('qwen35','qwen36'):
   initial=[j for j in reg['jobs'] if j['tag']==tag]
   if any(len(outcomes(Path(j['folder'])))<j['planned'] for j in initial):continue
   group=[j for j in extra if j['tag']==tag]
   if not group or all(len(outcomes(Path(j['folder'])))>=j['planned'] for j in group):
    current=[]
    for template in [j for j in initial if j['seed']==222]:
     spec=read(Path(template['spec']));name=f"{tag}_automationbench_{template['arm']}_s{seeds[tag]}";folder=D/'jobs'/name;folder.mkdir(exist_ok=True)
     spec.update(id=name,folder=str(folder),seed=seeds[tag],dispatch_chunk=600,deadline_epoch=end)
     write(folder/'job.json',spec);current.append(dict(template,id=name,folder=str(folder),seed=seeds[tag],spec=str(folder/'job.json')))
    extra.extend(current);seeds[tag]+=111;group=current
    write(D/'additional_seed_registration.json',dict(at=time.time(),deadline_epoch=end,jobs=extra,protocol='Only start after every initially registered full run for this model is complete; monotonically increasing fixed seeds, unchanged methods and budgets, preserve all valid scores.'))
   for j in group:
    key=j['id'];p=children.get(key)
    if p is not None and p.poll() is not None:p.wait();children.pop(key)
    if len(outcomes(Path(j['folder'])))>=j['planned'] or key in children:continue
    spec=read(Path(j['spec']))
    with socket.socket() as sock:sock.bind(('0.0.0.0',0));spec['port']=sock.getsockname()[1]
    write(Path(j['spec']),spec);f=Path(j['folder']);children[key]=launch('run_spare_full_round540.py',f/'supervisor.json',f/'queue.log',env,('--job',j['spec']))
  write(D/'seed_refill_status.json',dict(at=time.time(),deadline_epoch=end,initial_full_runs_first=True,additional_jobs=len(extra),active=sum(p.poll() is None for p in children.values())))
  time.sleep(60)
 for p in children.values():p.wait()
if __name__=='__main__':main()
