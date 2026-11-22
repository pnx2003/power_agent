"""Read-only runtime snapshot on one still-owned public source preparation VM."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import time

from agentbay import AgentBay
from dotenv import load_dotenv
from loguru import logger

ROOT = Path('/cpfs01/pnx/power_agent')


def main(label, task):
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for key in ['http_proxy', 'https_proxy', 'all_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY']:
        os.environ.pop(key, None)
    logger.remove()
    logger.disable('agentbay')
    manifest = ROOT / 'artifacts' / ('tmax_training_environment_probe_' + label + '_20261011.json')
    progress = ROOT / 'artifacts' / ('tmax_env_probe_' + task + '_' + label + '_20261011/native_preparation_progress.json')
    output = ROOT / 'artifacts' / ('tmax_owned_public_runtime_' + label + '_20261011.json')
    report = dict(pid=os.getpid(), task=task, source_preparation_manifest=str(manifest),
                  read_only=True, model_calls=0, hidden_verifier_read_or_uploaded=False,
                  source_prepared_does_not_establish_user_manager_or_firewall_feasibility=True)
    start = time.monotonic()
    while time.monotonic() - start < 3600:
        try:
            row = json.loads(manifest.read_text())['tasks'][task]
            native = json.loads(progress.read_text())
        except (FileNotFoundError, KeyError, json.JSONDecodeError):
            time.sleep(10)
            continue
        if row.get('cleanup_complete'):
            report.update(phase='owner_cleaned_before_runtime_observation', observed=False)
            break
        if native['phase'] in ['preparing_vm_docker', 'vm_docker_prepared']:
            time.sleep(10)
            continue
        report['vm_session'] = native['vm_session']
        container = 'harbor-tmax-probe-' + task + '_' + label
        if not native['phase'].startswith(('preparing_standard_native', 'standard_native_helpers',
                                            'preparing_native_container', 'staging_native_target',
                                            'replaying_original_public', 'preserving_original_public')):
            time.sleep(10)
            continue
        # Ownership is revalidated immediately before attaching. No create,
        # rebuild, stop, capabilities change, service start or fixture mutation.
        if json.loads(manifest.read_text())['tasks'][task].get('cleanup_complete'):
            continue
        session = AgentBay().get(native['vm_session']).session
        session.link_url = ''
        session.token = ''
        loop = ('for n,c in cmds.items():\n try:\n'
                '  q=subprocess.run(c,capture_output=True,text=True,timeout=10);r[n]=dict(return_code=q.returncode,stdout=q.stdout,stderr=q.stderr)\n'
                ' except Exception as e:r[n]=dict(error=type(e).__name__+": "+str(e))')
        program = "import json,os,subprocess;from pathlib import Path; cmds={'root_user_manager':['systemctl','--user','is-system-running'],'task_user_manager':['su','-s','/bin/bash','user','-c','systemctl --user is-system-running'],'iptables_readonly_rules':['iptables','-S']};r={'pid1_comm':Path('/proc/1/comm').read_text().strip(),'observed_euid':os.geteuid(),'capability_status':[l for l in Path('/proc/self/status').read_text().splitlines() if l.startswith(('CapEff:','CapBnd:'))]};exec(" + repr(loop) + ");print(json.dumps(r))"
        compile(program, '<owned-readonly-runtime-snapshot>', 'exec')
        command = 'sudo docker exec ' + shlex.quote(container) + ' python3 -c ' + shlex.quote(program)
        result = session.command.run(command, timeout_ms=45000)
        report.update(phase='actual_owned_source_runtime_observed', observed=True,
                      at=datetime.now(timezone.utc).isoformat(), return_code=result.exit_code,
                      stdout=result.stdout or result.output, stderr=result.stderr)
        break
    else:
        report.update(phase='bounded_runtime_observer_expired', observed=False)
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--label', required=True)
    parser.add_argument('--task', required=True)
    args = parser.parse_args()
    main(args.label, args.task)
