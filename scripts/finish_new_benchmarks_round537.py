"""Resume the known Pier metadata repair at the old pilot's idle boundary."""
import fcntl,json,os,subprocess,time
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');D=R/'artifacts/new_benchmarks_round537_20261106';P=R/'.venvs/new_benchmarks_round537/bin/python'
def read(p):return json.loads(p.read_text()) if p.exists() else {}
def main():
    with (D/'finish.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        marker=D/'metadata_repair_restart.json'
        while not marker.exists():
            status=read(D/'deepswe_queue.json');state=read(D/'deepswe_queue_supervisor.json')
            process=Path('/proc')/str(state.get('supervisor_pid',0))/'cmdline'
            alive=process.exists() and b'process_supervisor_round457.py' in process.read_bytes()
            if status.get('phase')=='pilot_infrastructure_failed' and not alive:
                failures=[read(p) for p in (D/'deepswe').glob('*/tasks/*/outcome_*.json')]
                if any(r.get('exception')=='TypeError' for r in failures):
                    env=dict(os.environ,PYTHONPATH=str(R),LITELLM_LOCAL_MODEL_COST_MAP='True',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',RAYON_NUM_THREADS='2')
                    for key in list(env):
                        if key.lower() in ('http_proxy','https_proxy','all_proxy'):env.pop(key)
                    with (D/'deepswe_queue.log').open('ab') as log:
                        child=subprocess.Popen([str(P),str(R/'scripts/process_supervisor_round457.py'),'--state',str(D/'deepswe_queue_supervisor.json'),'--',str(P),str(R/'scripts/queue_deepswe_round537.py')],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
                    marker.write_text(json.dumps(dict(at=time.time(),new_supervisor=child.pid,repair='Initialize nullable Pier AgentContext.metadata; preserve all valid outcomes and retry infrastructure failures only'),indent=2))
                    # This controller is itself supervised; keep ownership
                    # alive until the resumed queue has finished its work.
                    child.wait()
                    return
                return
            if status.get('phase') in ('full_matrix_running','complete','remaining_infrastructure_failures'):return
            time.sleep(30)
if __name__=='__main__':main()
