"""Recover completed official archives; never resample tasks or edit live manifests."""
import ast,base64,concurrent.futures,json,os,shlex,subprocess,sys,tarfile,time,threading
from datetime import datetime,timezone
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');sys.path.insert(0,str(R));D=R/'artifacts/skills_repair_round520_20261105'
for k in list(os.environ):
 if k.lower() in ('http_proxy','https_proxy','all_proxy'):os.environ.pop(k)
os.environ['AGENTBAY_LOG_LEVEL']='CRITICAL'
from power_agent.agentbay_key_pool_round395 import install,PRIVATE
install()
from agentbay import AgentBay
from loguru import logger
logger.remove()
KEY=json.loads(PRIVATE.read_text())['keys'][0]
tree=ast.parse((R/'scripts/run_skillsbench_official_round310.py').read_text());names={'command','download_trial_archive','extract_trial_archive','collect_trial_outcome','verifier_setup_error','save','now'};functions=ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[]);code=compile(functions,'official_archive_recovery520','exec')
def recover(t):
 o=dict(t,at=time.time())
 try:
  session=AgentBay(api_key=KEY).get(t['session_id']).session
  if not session:return dict(o,phase='session_unavailable')
  remote=t['remote'];check=session.command.run('if test -f '+shlex.quote(remote+'.rc')+'; then cat '+shlex.quote(remote+'.rc')+'; else echo RUNNING; fi',timeout_ms=10000)
  if not check.success:return dict(o,phase='probe_failed')
  rc=check.output.strip()
  if rc=='RUNNING':return dict(o,phase='kept_running')
  local=Path(t['attempt']);ns=dict(globals(),D=Path(t['folder']));exec(code,ns)
  ns['command'](session,'sudo sh -c '+shlex.quote('test -f '+remote+'.tar.gz || (mkdir -p '+remote+'; cp '+remote+'.log '+remote+'/runner.log; tar -czf '+remote+'.tar.gz -C '+remote+' .; chmod 644 '+remote+'.tar.gz)'),timeout=60)
  ns['download_trial_archive'](session,remote+'.tar.gz',local/'artifacts.tar.gz');ns['extract_trial_archive'](local);out=ns['collect_trial_outcome'](local,t['task'],rc)
  return dict(o,phase='recovered_valid' if out['valid'] else 'recovered_infrastructure_error',outcome=out)
 except Exception as e:return dict(o,phase='error',error=type(e).__name__)
def main():
 ts=json.loads((D/'recovery_targets.json').read_text());rows=[]
 with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
  for out in pool.map(recover,ts):
   rows.append(out);p=D/'artifact_recovery.json';temp=p.with_suffix('.tmp');temp.write_text(json.dumps(dict(at=time.time(),planned=len(ts),completed=len(rows),rows=rows),indent=2));temp.replace(p)
 print(json.dumps({'completed':len(rows),'valid_recovered':sum(x['phase']=='recovered_valid' for x in rows)}))
if __name__=='__main__':main()
