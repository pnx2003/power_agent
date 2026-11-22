"""Hand off new-host Skills controllers while retaining running official tasks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import queue_eight_node_round428 as queue
from power_agent.skills_image_round430 import RUN, selection


def processes():
    rows = []
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            argv = [x.decode() for x in path.read_bytes().split(b'\0') if x]
        except (OSError, UnicodeError):
            continue
        rows.append((int(path.parent.name), argv))
    return rows


def plan(port_base=27000):
    status = queue.tuning.read(queue.RUN / 'status.json')
    registration = queue.prepare()
    jobs = {j['id']: j for j in registration['jobs']}
    procs = processes()
    rows = []
    for name, active in status['active'].items():
        job = jobs[name]
        if active['role'] not in queue.NEW or job['benchmark'] != 'skillsbench':
            continue
        folder = Path(job['folder'])
        manifest = queue.tuning.read(folder / 'manifest.json')
        state = queue.tuning.read(folder / 'retry_controller_round315.json')
        protected = {r.get('worker') for r in manifest.get('rows', [])
                     if not r.get('valid') and r.get('phase') == 'running'}
        replacement = {worker: w['session_id'] for worker, w in state.get('workers', {}).items()
                       if worker not in protected and w.get('phase') in ['installing', 'allocating', 'failed']
                       and w.get('session_id')}
        retry = []
        gateways = []
        for pid, argv in procs:
            if any(a.endswith('/run_skillsbench_retry_round315.py') for a in argv):
                try:
                    env = dict(x.split('=', 1) for x in (Path('/proc') / str(pid) / 'environ').read_bytes()
                               .decode(errors='replace').split('\0') if '=' in x)
                except OSError:
                    continue
                if env.get('SKILLSBENCH_RUN_DIR') == str(folder):
                    retry.append(pid)
            try:
                ppid = int((Path('/proc') / str(pid) / 'stat').read_text().rsplit(')', 1)[1].split()[1])
            except OSError:
                continue
            if ppid == active['pid'] and '-c' in argv:
                gateways.append(pid)
        rows.append(dict(id=name, job=job, active=active, retry_pids=retry,
            old_gateway_pids=gateways, protected_workers=sorted(protected), replace_preparations=replacement,
            valid_before=sum(bool(r.get('valid')) for r in manifest.get('rows', [])),
            port=port_base + len(rows)))
    return status, rows


def terminate(pid):
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        pass


def run(out=RUN, keep_preparations=False, port_base=27000):
    status, rows = plan(port_base)
    if keep_preparations:
        for row in rows:
            row['replace_preparations'] = {}
    out.mkdir(parents=True, exist_ok=True)
    queue.tuning.write(out / 'handoff_plan.json', dict(at=time.time(), image_id=selection()[0], jobs=rows))
    supervisor = queue.tuning.read(queue.RUN / 'supervisor.json')
    terminate(supervisor['pid'])
    terminate(status['pid'])
    for _ in range(100):
        if not queue.old.process_live(status['pid']):
            break
        time.sleep(.05)
    retired = []
    for row in rows:
        folder = Path(row['job']['folder'])
        terminate(row['active']['pid'])
        for pid in row['retry_pids']:
            terminate(pid)
        # Existing gateways and relay consumers stay alive during the handoff.
        # Only pre-evaluation VMs with no running manifest row are replaced.
        time.sleep(.15)
        state = queue.tuning.read(folder / 'retry_controller_round315.json')
        manifest = queue.tuning.read(folder / 'manifest.json')
        protected = {r.get('worker') for r in manifest.get('rows', [])
                     if not r.get('valid') and r.get('phase') == 'running'}
        for worker, session_id in row['replace_preparations'].items():
            if worker in protected:
                continue
            previous = state['workers'][worker]
            if previous.get('session_id') != session_id:
                continue
            state['workers'][worker] = dict(phase='allocating', retired_preparation_session=session_id,
                                           selected_image_id=selection()[0])
            retired.append(dict(folder=str(folder), worker=worker, session_id=session_id))
        queue.tuning.write(folder / 'retry_controller_round315.json', state)
        cmd = queue.command(row['job'], row['active']['endpoint'])
        cmd[cmd.index('--gateway-port') + 1] = str(row['port'])
        with (out / (row['id'] + '.log')).open('a') as log:
            child = subprocess.Popen(cmd, cwd=ROOT, env=queue.tuning.environment(), stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=log, start_new_session=True)
        row['new_pid'] = child.pid
        status['active'][row['id']] = dict(row['active'], pid=child.pid)
        print('SWITCH', row['id'], child.pid, 'retained_running', len(protected), flush=True)
    status.update(at=time.time(), image_switch430=selection()[0])
    queue.tuning.write(queue.RUN / 'status.json', status)
    with (queue.RUN / 'supervisor.log').open('a') as log:
        guard = subprocess.Popen([str(queue.tuning.PYTHON), '-u', str(ROOT / 'scripts/supervise_eight_node_round428.py')],
            cwd=ROOT, env=queue.tuning.environment(), stdin=subprocess.DEVNULL, stdout=log, stderr=log,
            start_new_session=True)
    # Remove local transports only for retired preparation sessions.
    retired_configs = {str(Path(r['folder']) / 'private' / (r['worker'] + '.json')) for r in retired}
    for pid, argv in processes():
        relay = any(a.endswith('/skillsbench_relay_worker_round310.py') for a in argv)
        tunnel = 'client' in argv and any(a.endswith('/chisel') for a in argv)
        if relay and '--config' in argv and argv[argv.index('--config') + 1] in retired_configs:
            terminate(pid)
        if tunnel and any(r['session_id'] in a for r in retired for a in argv):
            terminate(pid)
    from power_agent.agentbay_key_pool_round395 import install
    install()
    from agentbay import AgentBay
    from loguru import logger
    logger.remove(); logger.disable('agentbay')
    keys = json.loads(Path('/cpfs01/pnx/.codex_lhy/agentbay_key_pool_round395.json').read_text())['keys']
    def discard(row):
        try:
            client = AgentBay(api_key=keys[0])
            session = client.get(row['session_id']).session
            return dict(row, deleted=not session or bool(client.delete(session).success))
        except Exception as error:
            return dict(row, error=type(error).__name__)
    with ThreadPoolExecutor(max_workers=6) as pool:
        cleanup = list(pool.map(discard, retired))
    queue.tuning.write(out / 'handoff_result.json', dict(at=time.time(), image_id=selection()[0], jobs=rows,
        retired_preparations=cleanup, protected_running_workers=sum(len(r['protected_workers']) for r in rows),
        supervisor_pid=guard.pid, official_task_budgets_and_scores_retained=True))
    print('DONE', len(rows), 'groups; retired preparations', len(retired), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--keep-preparations', action='store_true')
    parser.add_argument('--port-base', type=int, default=27000)
    parser.add_argument('--output-name')
    args = parser.parse_args()
    if args.dry_run:
        status, rows = plan()
        print(json.dumps(dict(groups=len(rows), retire_preparations=sum(len(r['replace_preparations']) for r in rows),
            protected_running=sum(len(r['protected_workers']) for r in rows),
            jobs=[dict(id=r['id'], role=r['active']['role'], retire=len(r['replace_preparations']),
                       protected=len(r['protected_workers'])) for r in rows]), indent=2))
    else:
        out=ROOT/'artifacts'/args.output_name if args.output_name else RUN
        run(out,args.keep_preparations,args.port_base)
