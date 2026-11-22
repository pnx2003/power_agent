"""Real long audio while twelve Qwen callers decode on the shared host."""
import base64,concurrent.futures,json,os,threading,time,urllib.request
from pathlib import Path
ROOT=Path('/cpfs01/pnx/power_agent');RUN=ROOT/'artifacts/qwen_gemma_rebalance_round478_20261101';stop=threading.Event();started=threading.Barrier(13);monitor_stop=threading.Event();loads=[]
def post(endpoint,payload):
 op=urllib.request.build_opener(urllib.request.ProxyHandler({}));request=urllib.request.Request(endpoint+'/v1/chat/completions',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
 with op.open(request,timeout=600) as r:return json.load(r)
def worker(index):
 rows=[];started.wait()
 while not stop.is_set():
  at=time.time()
  try:
   j=post('http://109.22.128.169:18601',dict(model='Qwen/Qwen3.5-35B-A3B',messages=[dict(role='user',content=f'Explain how to implement a stable merge sort in Python, with an example. Request {index}.')],max_tokens=1024,temperature=.6));rows.append(dict(at=at,elapsed=time.time()-at,ok=bool(j.get('choices')),usage=j.get('usage')))
  except Exception as e:rows.append(dict(at=at,error=repr(e)));break
 return rows
def monitor():
 op=urllib.request.build_opener(urllib.request.ProxyHandler({}))
 while not monitor_stop.is_set():
  try:
   with op.open('http://109.22.128.169:18601/get_load',timeout=2) as response:j=json.load(response)
   loads.append(dict(at=time.time(),active=sum(r['num_reqs']-r['num_waiting_reqs'] for r in j),waiting=sum(r['num_waiting_reqs'] for r in j)))
  except OSError:pass
  monitor_stop.wait(.5)
def main():
 for k in list(os.environ):
  if k.lower() in ['http_proxy','https_proxy','all_proxy']:os.environ.pop(k)
 proof=json.loads((RUN/'gemma/long_audio_probe.json').read_text());file=Path(proof['file']);audio=dict(type='input_audio',input_audio=dict(format='wav',data=base64.b64encode(file.read_bytes()).decode()))
 start=time.time();observer=threading.Thread(target=monitor);observer.start()
 with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
  futures=[pool.submit(worker,i) for i in range(12)];started.wait();time.sleep(1)
  gemma_started_at=time.time()
  try:
   gemma=post('http://109.22.128.169:18902',dict(model='gemma-4-e2b-it-audio',messages=[dict(role='user',content=[audio,dict(type='text',text='Summarize the entire recording, preserving numbers and requests from every segment.')])],max_completion_tokens=1024,temperature=.6));gemma_ok=bool(gemma.get('choices') and gemma['choices'][0]['message'].get('content'))
  except Exception as e:gemma=dict(error=repr(e));gemma_ok=False
  finally:gemma_finished_at=time.time();stop.set()
  rows=[r for f in futures for r in f.result()]
 monitor_stop.set();observer.join()
 samples=[json.loads(x) for x in (RUN/'memory_samples.jsonl').open()]
 memory=[g for s in samples if start<=s['at']<=time.time() for g in s['gpus'] if g['index']==7]
 peak=max((r['active'] for r in loads if gemma_started_at<=r['at']<=gemma_finished_at),default=0)
 result=dict(gemma_started_at=gemma_started_at,gemma_finished_at=gemma_finished_at,peak_active_qwen_during_gemma=peak,load_samples=loads,gpu7_peak_used_mib=max((g['used_mib'] for g in memory),default=None),gpu7_min_free_mib=min((g['total_mib']-g['used_mib'] for g in memory),default=None),at=time.time(),started_at=start,elapsed=time.time()-start,qwen_callers=12,qwen_requests=len(rows),qwen_errors=[r for r in rows if not r.get('ok')],gemma_passed=gemma_ok,passed=gemma_ok and peak>=12 and bool(rows) and all(r.get('ok') for r in rows),long_audio_file=str(file),duration=proof['duration'],qwen=rows,gemma=gemma)
 (RUN/'shared_gpu_stress.json').write_text(json.dumps(result,indent=2,ensure_ascii=False));print(json.dumps({k:result[k] for k in ['elapsed','qwen_callers','qwen_requests','qwen_errors','gemma_passed','passed']}))
if __name__=='__main__':main()
