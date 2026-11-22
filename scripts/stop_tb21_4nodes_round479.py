"""One-shot stop of the user-selected DLC job at Nov2 09:30 Asia/Shanghai."""
import argparse,fcntl,json,os,socket,subprocess,time
from pathlib import Path
ROOT=Path('/cpfs01/pnx/power_agent');RUN=ROOT/'artifacts/stop_tb21_4nodes_round479_20261101'
JOB='dlc1aqvb4b9z28mh'
def write(name,value):
 path=RUN/name;temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(dict(at=time.time(),**value),indent=2));temporary.replace(path)
def api(method,path):
 command=['aliyun','pai-dlc',method,path]
 if method=='GET':command.extend(['--IsShared','true'])
 p=subprocess.run(command,capture_output=True,text=True,timeout=45)
 if p.returncode:raise RuntimeError(p.stderr[:1200])
 return json.loads(p.stdout)
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--dry-run',action='store_true');args=parser.parse_args()
 for key in list(os.environ):
  if key.lower() in ['http_proxy','https_proxy','all_proxy']:os.environ.pop(key)
 config=json.loads((RUN/'schedule.json').read_text());due=config['stop_at_epoch']
 if args.dry_run:
  print(json.dumps(dict(job_id=JOB,display_name='tb21_4nodes_clone',stop_at_beijing=config['stop_at_beijing'],stop_at_utc=config['stop_at_utc'],seconds_remaining=due-time.time(),would_stop_now=time.time()>=due,stop_api_called=False),indent=2));return
 with (RUN/'scheduler.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  while time.time()<due:
   if (RUN/'cancel.json').exists():write('status.json',dict(phase='cancelled',job_id=JOB));return
   remaining=due-time.time();write('status.json',dict(phase='armed',job_id=JOB,display_name='tb21_4nodes_clone',stop_at_beijing=config['stop_at_beijing'],stop_at_utc=config['stop_at_utc'],seconds_remaining=remaining,scheduler_pid=os.getpid(),host=socket.gethostname(),stop_requested=False))
   time.sleep(min(60,max(.05,remaining)))
  while True:
   if (RUN/'cancel.json').exists():write('status.json',dict(phase='cancelled',job_id=JOB));return
   try:
    job=api('GET',f'/api/v1/jobs/{JOB}');state=job['Status']
    if state in ['Stopped','Failed','Succeeded','Deleted']:
     result=dict(phase='completed',job_id=JOB,final_job_status=state,scheduled_epoch=due,stop_at_beijing=config['stop_at_beijing'],stopped_observed_at=time.time());write('result.json',result);write('status.json',result);return
    if state not in ['Stopping','Deleting']:
     write('status.json',dict(phase='requesting_stop',job_id=JOB,stop_at_beijing=config['stop_at_beijing'],scheduled_epoch=due,request_at=time.time()))
     result=api('POST',f'/api/v1/jobs/{JOB}/stop');write('stop_response.json',dict(job_id=JOB,response=result,scheduled_epoch=due,stop_requested_at=time.time()))
    write('status.json',dict(phase='waiting_for_stopped',job_id=JOB,last_job_status=state,stop_at_beijing=config['stop_at_beijing']));time.sleep(5)
   except Exception as e:
    write('status.json',dict(phase='retrying_stop',job_id=JOB,error=str(e),stop_at_beijing=config['stop_at_beijing']));time.sleep(30)
if __name__=='__main__':main()
