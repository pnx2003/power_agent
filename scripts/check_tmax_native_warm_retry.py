"""Read-only native warm retry phase on the VM observed in its owned PID."""
from datetime import datetime, timezone
import argparse
import json
import os
from pathlib import Path
from agentbay import AgentBay
from dotenv import load_dotenv
from loguru import logger

ROOT=Path('/cpfs01/pnx/power_agent')
CONTAINER='__TMAX_OWNED_CONTAINER__'
COMMAND='''printf 'NATIVE_DOCKER_CONTAINERS\\n'; sudo docker ps --format '{{.Names}} {{.Status}}';
printf 'HOST_APT_DPKG_PROCESSES\\n'; ps -eo pid,etime,comm | awk '$3 == "apt-get" || $3 == "dpkg"';
printf 'PENDING_NATIVE_COMMAND_PHASES\\n';
for d in /tmp/harbor-exec-*; do
 if test -f "$d/command.sh" && ! test -f "$d/exit"; then
  printf '%s ' "$d";
  if grep -q 'apt-get' "$d/command.sh"; then printf 'apt'; fi;
  if grep -q 'docker load' "$d/command.sh"; then printf 'image_load'; fi;
  if grep -q 'docker build' "$d/command.sh"; then printf 'source_build'; fi;
  printf '\\n'; tail -n 4 "$d/stdout"; tail -n 2 "$d/stderr";
 fi;
done;
sudo docker exec '''+CONTAINER+''' sh -c 'printf "NATIVE_STANDARD_PACKAGE_SETUP\\n"; test ! -f /tmp/harbor-package-setup.ready || echo PACKAGE_SETUP_READY; tail -n 6 /tmp/harbor-apt-update.log 2>/dev/null; tail -n 6 /tmp/harbor-apt-install.log 2>/dev/null; printf "APT_PARTIAL_BYTES\\n"; find /var/lib/apt/lists/partial -type f -printf "%f %s bytes\\n" 2>/dev/null; printf "PUBLIC_WHEEL_STAGING\\n"; test ! -e /tmp/tmax-public-wheels.tar || stat -c %s /tmp/tmax-public-wheels.tar; test ! -s /home/user/data.csv || wc -l /home/user/data.csv' '''

def main(progress, run_label):
 load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
 for k in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy']: os.environ.pop(k,None)
 logger.remove(); logger.disable('agentbay')
 native=json.loads(progress.read_text())
 task=Path(native['environment_source']).parent.name
 probe_path=ROOT/'artifacts'/('tmax_training_environment_probe_'+run_label+'_20261011.json')
 probe=json.loads(probe_path.read_text())
 row=probe['tasks'][task]
 if row['cleanup_complete']:
  print(json.dumps(dict(phase='already_terminal_and_cleaned',probe=str(probe_path))));return
 session_id=native['vm_session']
 container='harbor-tmax-probe-'+task+'_'+run_label
 session=AgentBay().get(session_id).session
 session.link_url='';session.token=''
 result=session.command.run(COMMAND.replace(CONTAINER,container),timeout_ms=30000)
 report=dict(at=datetime.now(timezone.utc).isoformat(),owned_pid=probe['pid'],vm_session=session_id,ownership_evidence='Owned native probe preparation progress artifact '+str(progress),read_only=True,model_calls=0,return_code=result.exit_code,stdout=result.stdout or result.output,stderr=result.stderr)
 output=ROOT/'artifacts'/('tmax_native_warm_retry_progress_'+run_label+'_20261011.json')
 output.write_text(json.dumps(report,indent=2)+'\n')
 with (ROOT/'artifacts'/('tmax_native_warm_retry_progress_history_'+run_label+'_20261011.jsonl')).open('a') as history:
  history.write(json.dumps(report)+'\n')
 print(json.dumps(report,indent=2))

if __name__=='__main__':
 parser=argparse.ArgumentParser()
 parser.add_argument('--progress',type=Path,required=True)
 parser.add_argument('--run-label',required=True)
 args=parser.parse_args()
 main(args.progress,args.run_label)
