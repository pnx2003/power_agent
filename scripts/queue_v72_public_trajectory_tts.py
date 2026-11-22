"""Wait for superseded trial clients to clean up, then launch the new pilot."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time


def old_client_alive(pid):
    try:
        command=Path(f'/proc/{pid}/cmdline').read_text()
    except FileNotFoundError:
        return False
    return any(script in command for script in ['scripts.run_tb21_v71_action_pool_power',
                                                'scripts.run_tb21_v72_public_trajectory_tts'])


def run(path):
    plan=json.loads(path.read_text())
    state_path=Path(plan['state'])
    state=dict(status='waiting_previous_cleanup', previous_pids=plan['previous_pids'],
               job=plan['job'], config_plan=plan['config_plan'])
    def save():
        state['updated_at']=datetime.now(timezone.utc).isoformat()
        temporary=state_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(state,indent=2)+'\n')
        temporary.replace(state_path)
    save()
    while any(old_client_alive(pid) for pid in plan['previous_pids']):
        time.sleep(10)
    with Path(plan['log']).open('ab') as log:
        process=subprocess.Popen(['bash',plan['runner'],'--config-plan',plan['config_plan'],'--run'],
            cwd=plan['root'],start_new_session=True,stdin=subprocess.DEVNULL,
            stdout=log,stderr=subprocess.STDOUT)
    state.update(status='running',pid=process.pid);save()
    process.wait()
    state.update(status='completed' if process.returncode==0 else 'failed',returncode=process.returncode)
    save()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    run(parser.parse_args().plan)
