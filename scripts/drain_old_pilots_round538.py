"""Let in-flight pilots finish, then retire only the superseded controllers."""
import json,os,signal,time
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');D=R/'artifacts/full_six_nodes_round538_20261106';OLD=R/'artifacts/new_benchmarks_round537_20261106'
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def alive(state):
    pid=read(state).get('supervisor_pid');p=Path('/proc')/str(pid)/'cmdline'
    return bool(pid and p.exists() and b'process_supervisor_round457.py' in p.read_bytes() and str(state).encode() in p.read_bytes())
def main():
    done=set()
    while len(done)<2:
        for bench in ('deepswe','saas'):
            if bench in done:continue
            state=OLD/(bench+'_queue_supervisor.json');status=read(OLD/(bench+'_queue.json'))
            running=alive(state)
            if running and status.get('phase') in ('base_main_end_to_end_pilot','waiting_for_browser_runtime','exporting_ready_runtime','waiting_for_official_evaluator_smoke'):continue
            if running:
                os.kill(read(state)['supervisor_pid'],signal.SIGTERM)
                continue
            value=dict(at=time.time(),phase='drained',previous_phase=status.get('phase'),scope='Only superseded round537 new-benchmark controllers; original experiments untouched')
            (D/(bench+'_old_drained.json')).write_text(json.dumps(value,indent=2));done.add(bench)
        time.sleep(2)
if __name__=='__main__':main()
