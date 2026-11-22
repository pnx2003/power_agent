"""Drain observed leaking old controllers, then resume missing outcomes only."""
import collections
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.queue_skills_tuning_round416 import write
from scripts.process_admission_round457 import admission_allowed
from scripts.process_supervisor_round457 import processes
RUN=ROOT/'artifacts/skills_mainline_scale_round461_20261101'
PY=ROOT/'artifacts/clawarena_team_env_round305/bin/python'

def patch_helpers(directory):
    helper=directory/'background_processes_round457.py'
    if helper.resolve()!=(ROOT/'scripts/background_processes_round457.py').resolve():shutil.copyfile(ROOT/'scripts/background_processes_round457.py',helper)
    p=directory/'run_skillsbench_corrected_round312.py'
    if p.exists():
        s=p.read_text();needle='    relay_pids.extend(child.pid for child in relays)\n'
        if needle in s and 'for child in relays:\n        track(child)' not in s:
            s=s.replace(needle,needle+'    from scripts.background_processes_round457 import track\n    for child in relays:\n        track(child)\n');p.write_text(s)
    p=directory/'run_skillsbench_official_round310.py'
    if p.exists():
        s=p.read_text();needle='        relay_children.append((identifier,child))\n'
        if needle in s and '        track(child)' not in s:
            s=s.replace(needle,needle+'        from scripts.background_processes_round457 import track\n        track(child)\n');p.write_text(s)
    p=directory/'run_skillsbench_retry_round315.py'
    if p.exists():
        s=p.read_text()
        if '        track(child)' not in s:
            needle='        for _ in range(100):\n'
            s=s.replace(needle,'        from scripts.background_processes_round457 import track\n        track(child)\n'+needle,1)
        if '    track(child)\n    for _ in range(20)' not in s:
            needle='    for _ in range(20):\n'
            s=s.replace(needle,'    from scripts.background_processes_round457 import track\n    track(child)\n'+needle,1)
        p.write_text(s)
    for p in directory.glob('*round31[025].py'):compile(p.read_text(),str(p),'exec')

def main():
    rows=processes();counts=collections.Counter(parent for parent,state,_ in rows.values() if state=='Z');targets=[]
    for retry_pid,count in counts.items():
        if count<4:continue
        try:
            argv=[os.fsdecode(x) for x in Path(f'/proc/{retry_pid}/cmdline').read_bytes().split(b'\0') if x]
            script=next(Path(x) for x in argv if x.endswith('/run_skillsbench_retry_round315.py'))
            outer_pid=rows[retry_pid][0];command=[os.fsdecode(x) for x in Path(f'/proc/{outer_pid}/cmdline').read_bytes().split(b'\0') if x]
            if not any(x.endswith(('/run_skills_research_round458.py','/queue_glm_benchmarks_round403.py')) for x in command):continue
            env={os.fsdecode(x.split(b'=',1)[0]):os.fsdecode(x.split(b'=',1)[1]) for x in Path(f'/proc/{outer_pid}/environ').read_bytes().split(b'\0') if b'=' in x}
            retry_env={os.fsdecode(x.split(b'=',1)[0]):os.fsdecode(x.split(b'=',1)[1]) for x in Path(f'/proc/{retry_pid}/environ').read_bytes().split(b'\0') if b'=' in x}
            folder=Path(retry_env['SKILLSBENCH_RUN_DIR']);patch_helpers(script.parent)
            write(folder/'stop_new_tasks_round433.json',dict(at=time.time(),reason='Drain old helper ownership; finish every active official task, then resume missing outcomes with reaping.'))
            targets.append(dict(folder=str(folder),outer_pid=outer_pid,retry_pid=retry_pid,zombies=count,command=command,env=env,state='draining'))
        except (FileNotFoundError,StopIteration,KeyError):continue
    children={}
    while targets:
        rows=processes()
        for t in targets:
            if t['state']!='draining' or t['outer_pid'] in rows or t['retry_pid'] in rows or not admission_allowed():continue
            folder=Path(t['folder']);(folder/'stop_new_tasks_round433.json').unlink(missing_ok=True)
            if '--job' in t['command']:
                job=json.loads(Path(t['command'][t['command'].index('--job')+1]).read_text())
                # Another owner may already have resumed the same directory.
                coordinator=folder/'coordinator.lock'
                if coordinator.exists():
                    import fcntl
                    with coordinator.open('a') as lock:
                        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                        except BlockingIOError:t['state']='resumed_by_existing_owner';continue
            env=t['env']
            for k in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY']:env.pop(k,None)
            name='helper_resume_'+str(t['outer_pid'])
            with (RUN/(name+'.log')).open('a') as log:
                p=subprocess.Popen([str(PY),'-u',str(ROOT/'scripts/process_supervisor_round457.py'),'--state',str(RUN/(name+'_supervisor.json')),'--',*t['command']],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
            children[name]=p;t.update(state='resumed',supervisor_pid=p.pid)
        for name,p in list(children.items()):
            if p.poll() is not None:del children[name]
        write(RUN/'old_helper_drain_status.json',dict(at=time.time(),targets=[{k:v for k,v in t.items() if k not in ['env','command']} for t in targets],rule='No active official task is interrupted; valid zero and positive outcomes retained; no model algorithm changed.'))
        if all(t['state']!='draining' for t in targets) and not children:break
        time.sleep(20)
if __name__=='__main__':main()
