"""Read the owned zero-actor Lean transport proof's actual Docker build stage."""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
from dotenv import load_dotenv
from loguru import logger
from agentbay import AgentBay

ROOT=Path('/cpfs01/pnx/power_agent')
OUT=ROOT/'artifacts/skills_lean_round25_installer_transport_actual_build_20261012.json'

def main():
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for k in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy'):os.environ.pop(k,None)
    logger.remove();logger.disable('agentbay')
    proof=json.loads((ROOT/'artifacts/skills_lean_installer_transport_native_proof_20261012.json').read_text())
    report=dict(at=datetime.now(timezone.utc).isoformat(),proof_phase=proof['phase'],native_session_id=proof.get('native_session_id'),actor_calls=0,model_calls=0,VM_calls=0,new_sessions_created=False,read_only=True)
    if proof.get('cleanup_complete'):
        report['proof']=proof
    elif proof.get('native_session_id'):
        lookup=AgentBay().get(proof['native_session_id']);report['owned_native_VM_lookup_success']=lookup.success
        if lookup.success:
            s=lookup.session;s.link_url='';s.token=''
            command='if test -f /tmp/skillsbench-lean-installer-build.log; then stat -c "log_mtime=%Y log_bytes=%s" /tmp/skillsbench-lean-installer-build.log; tail -18 /tmp/skillsbench-lean-installer-build.log; fi; if test -f /tmp/skillsbench-lean-installer-build.rc; then cat /tmp/skillsbench-lean-installer-build.rc; fi; sudo docker ps --format "{{.ID}} {{.Status}} {{.Command}}"'
            r=s.command.execute_command(command,timeout_ms=30000)
            report['actual_stage_command_success']=r.success;report['actual_build_log_and_containers']=r.output
    OUT.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))

if __name__=='__main__':main()
