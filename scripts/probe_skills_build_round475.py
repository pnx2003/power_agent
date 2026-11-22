import concurrent.futures,json,shlex
from pathlib import Path
from loguru import logger
logger.remove();logger.disable('agentbay')
from agentbay import AgentBay
ROOT=Path('/cpfs01/pnx/power_agent');RUN=ROOT/'artifacts/skills_throughput_repair_round475_20261101'
keys=json.loads(Path('/cpfs01/pnx/.codex_lhy/agentbay_key_pool_round395.json').read_text())['keys']
def one(t):
 sid=t['sid'];owner=json.loads((ROOT/'artifacts/agentbay_key_pool_round395/owners'/f'{sid}.json').read_text())['key_id'];session=AgentBay(api_key=next(k for k in keys if k.endswith(owner))).get(sid).session
 source="""import json,subprocess,time
from pathlib import Path
p=Path(LOG)
text=p.read_text(errors='replace')[-24000:] if p.exists() else ''
print(json.dumps(dict(log_bytes=p.stat().st_size if p.exists() else 0,log_idle_seconds=round(time.time()-p.stat().st_mtime) if p.exists() else None,network_retries=text.count('Retrying'),download_mentions=text.count('Downloading'),error_mentions=text.count('ERROR'),image_cached=subprocess.run(['sudo','docker','image','inspect',IMAGE],capture_output=True).returncode==0,containers=subprocess.run(['sudo','docker','ps','--format','{{.Names}}'],capture_output=True,text=True).stdout.strip())))
""".replace('LOG',repr(t['remote']+'.log')).replace('IMAGE',repr('local/skillsbench-'+t['task']+':latest'))
 r=session.command.run('unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY\npython3 -c '+shlex.quote(source),timeout_ms=25000)
 return dict(task=t['task'],session=sid,probe=json.loads(r.stdout) if r.success else {'error':str(r.error_message)[:150]})
targets=[]
for j in json.loads((ROOT/'artifacts/skills_parameter_reuse_round469_20261101/registration.json').read_text())['jobs']:
 if j['tag']!='qwen35':continue
 f=Path(j['folder']);m=json.loads((f/'manifest.json').read_text());state=json.loads((f/'retry_controller_round315.json').read_text())
 for row in m['rows']:
  if row['phase']!='running' or row.get('execution_stage')!='environment_build':continue
  p=max((f/'trials'/'thought05'/row['task']).glob('attempt*/launch.json'),key=lambda x:x.stat().st_mtime,default=None)
  if p:
   d=json.loads(p.read_text());args=d['command'];targets.append(dict(task=row['task'],sid=d['session_id'],remote=args[args.index('--jobs-dir')+1]))
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
 out=[]
 for future in [pool.submit(one,t) for t in targets]:
  try:out.append(future.result())
  except Exception as e:out.append(dict(error=str(e)[:200]))
(RUN/'build_probes.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
