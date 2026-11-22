"""Complete queued TB ablations using cached VMs while SkillsBench runs tools."""
import argparse
import collections
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
ROOT=Path('/cpfs01/pnx/power_agent')
RUN=ROOT/'artifacts/qwen_gpu_fill_round398_20261027'
OLD=ROOT/'artifacts/progress_exploration_round355_20261025/jobs'
JOBS=['36_typed_precision08_s111','confirm375_ablate_error_types_s111','confirm375_ablate_precision_action_s111','40_typed_no_loop_s111','baseline379_baseline_recent_window5_s111','baseline379_baseline_normalized_cycle5_s111','baseline379_baseline_sentry_gate5_s111','26_fixed_t080_p050_s111']
ENDPOINTS=['http://127.0.0.1:18600','http://109.22.128.147:18600','http://109.22.128.160:18600']
sys.path.insert(0,str(ROOT))
def write(p,v):
    p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp-'+str(os.getpid()));q.write_text(json.dumps(v,indent=2)+'\n');q.replace(p)
def _prepare_source(old):
    source=RUN/'sources'/old.parent.name/old.name
    if (source/'ready398.json').exists():return source
    shutil.copytree(old,source,ignore=shutil.ignore_patterns('__pycache__'),dirs_exist_ok=True)
    for name in ['tb21_cached_image_round396.py','agentbay_key_pool_round395.py']:
        shutil.copyfile(ROOT/'power_agent'/name,source/'power_agent'/name)
    for path in (source/'scripts').glob('*.py'):
        s=path.read_text().replace('sys.path.insert(0,str(ROOT))','sys.path.insert(0,str(Path(__file__).resolve().parents[1]))').replace('sys.path.insert(0, str(ROOT))','sys.path.insert(0,str(Path(__file__).resolve().parents[1]))')
        path.write_text(s)
    entry=source/'scripts/terminal_trial_entry_round335.py';s=entry.read_text();needle='from power_agent.publication_trace_round186 import install_final_only_publication_dump'
    s=s.replace(needle,'from power_agent.agentbay_key_pool_round395 import install\ninstall()\n'+needle);entry.write_text(s)
    cap=source/'scripts/shared_endpoint_actor_reservations.py';s=cap.read_text();i=s.index('CAP_CONFIG=');j=s.index('\n',i);cap.write_text(s[:i]+f'CAP_CONFIG=Path({str(RUN/"endpoint_caps.json")!r})'+s[j:])
    write(source/'ready398.json',dict(original_source=str(old),sampling_modules_unchanged=True))
    return source

def prepare_source(old):
    lockpath=RUN/'sources'/old.parent.name/(old.name+'.lock')
    lockpath.parent.mkdir(parents=True,exist_ok=True)
    with lockpath.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return _prepare_source(old)

def run(name):
    from scripts import run_terminal_research_round335 as runner
    import power_agent.experiment_priority_round376 as priority
    priority.defer=lambda *a,**kw:False
    folder=OLD/name;job=json.loads((folder/'job.json').read_text())
    source=prepare_source(Path(job['source_snapshot']))
    job.update(source_snapshot=str(source),live_trial_limit=24,per_backend_live_trial_limit=8,native_request_slot_admission=True,attempt_limit=3)
    job.pop('task_endpoints',None)
    job['preloaded_image_tasks']=list(json.loads((ROOT/'artifacts/tb_image_probe_round396.json').read_text())['coverage']['covered'])
    manifest=json.loads((folder/'terminal_manifest.json').read_text());counts=collections.Counter(r['task'] for r in manifest['rows'])
    # Preserve every old attempt and first valid score; supply fresh infrastructure retries.
    for row in manifest['rows']:
        pid=row.get('pid')
        if pid:
            try:argv=Path(f'/proc/{pid}/cmdline').read_bytes()
            except FileNotFoundError:argv=b''
            if row['name'].encode() not in argv:row.pop('pid',None)
    write(folder/'terminal_manifest.json',manifest)
    job['unstarted_attempt_offsets']=dict(counts)
    write(folder/'job_round398.json',job)
    original_build_config=runner.build_config
    def build_config(template, job, task, endpoint, name, folder):
        config=original_build_config(template,job,task,endpoint,name,folder)
        config['environment']['kwargs'].update(session_create_lock_path='/tmp/agentbay-round398-'+job['id']+'.lock',session_create_min_interval_sec=3,session_create_failure_cooldown_sec=5)
        return config
    runner.build_config=build_config
    runner.ready_states=lambda:ENDPOINTS
    runner.campaign.D=RUN
    env=dict(os.environ,RESEARCH_BACKGROUND_JOB='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',RAYON_NUM_THREADS='1',LITELLM_LOCAL_MODEL_COST_MAP='True')
    for k in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy']:env.pop(k,None)
    write(RUN/(name+'.launch.json'),dict(pid=os.getpid(),job=job))
    result=runner.run_job(folder,job,env,{})
    write(RUN/(name+'.result.json'),result)
    print(json.dumps(result),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--job',choices=JOBS);args=p.parse_args()
    RUN.mkdir(parents=True,exist_ok=True)
    if args.job:return run(args.job)
    write(RUN/'endpoint_caps.json',dict(endpoint_caps={x.removeprefix('http://'):12 for x in ENDPOINTS}))
    rows=[]
    for name in JOBS:
        with (RUN/(name+'.log')).open('a') as log:
            child=subprocess.Popen([sys.executable,'-u',__file__,'--job',name],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        rows.append(dict(job=name,pid=child.pid))
    write(RUN/'controllers.json',rows);print(json.dumps(rows))
if __name__=='__main__':main()
