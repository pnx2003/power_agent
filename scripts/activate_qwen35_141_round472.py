"""Attach the corrected Qwen3.5 host to the existing Automation full run."""
import asyncio,fcntl,json,time
from pathlib import Path
import httpx
from scripts.queue_skills_tuning_round416 import write,read
from scripts.dlc_terminal_exec_round134 import run_python
ROOT=Path('/cpfs01/pnx/power_agent');RUN=ROOT/'artifacts/qwen35_141_automation_round472_20261101'
def main():
 with (RUN/'activation.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  endpoint='http://109.22.128.141:18600'
  while True:
   try:
    with httpx.Client(trust_env=False,timeout=4) as client:
     response=client.get(endpoint+'/get_model_info');response.raise_for_status();info=response.json()
     assert info['model_path']=='/cpfs01/models/Qwen/Qwen3.5-35B-A3B'
     client.get(endpoint+'/health').raise_for_status()
    with httpx.Client(trust_env=False,timeout=120) as client:
     result=client.post(endpoint+'/generate',json=dict(text='<|im_start|>user\nReply OK.<|im_end|>\n<|im_start|>assistant\n',sampling_params=dict(max_new_tokens=8,temperature=0)))
     result.raise_for_status()
    write(RUN/'readiness.json',dict(at=time.time(),model=info,endpoint=endpoint,smoke_status=result.status_code,passed=True));break
   except (httpx.HTTPError,AssertionError):
    write(RUN/'status.json',dict(at=time.time(),phase='waiting_for_qwen35',endpoint=endpoint,replacement=read(RUN/'replacement.json')['new_job']))
    time.sleep(10)
  output=asyncio.run(run_python('dlcptf8qzsmqf7nj',(RUN/'activate.py').read_text(),timeout=60))
  write(RUN/'status.json',dict(at=time.time(),phase='attached_to_existing_qwen35_full600',activation_output=output,endpoint=endpoint,per_host_cap=6))
if __name__=='__main__':main()
