"""Fixed24 once; admit at most8live drivers, rather than24cold VMs."""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path('/cpfs01/pnx/power_agent')
SOURCE=ROOT/'artifacts/evidence_probe_actor_source_round42_20261012'
OUT=ROOT/'artifacts/evidence_probe_owned_queue_round42_20261012.json'


def main():
    if OUT.exists():raise RuntimeError('Preserve this fixed once queue')
    manifest=json.loads((SOURCE/'driver-manifest.json').read_text())
    pending=list(manifest['trials']);children=[];rows=[]
    state=dict(pid=os.getpid(),phase='fixed24_running',started_at=datetime.now(timezone.utc).isoformat(),
        source=str(SOURCE),retry=False,rows=rows)
    def save():
        temporary=OUT.with_suffix('.tmp');temporary.write_text(json.dumps(state,indent=2)+'\n');temporary.replace(OUT)
    save()
    while pending or any(child.poll()is None for child,row in children):
        live=sum(child.poll()is None for child,row in children)
        while pending and live<8:
            item=pending.pop(0)
            name=item['name'];log=ROOT/'logs'/(name+'.log')
            with log.open('x')as stream:
                child=subprocess.Popen([sys.executable,'-m','scripts.run_evidence_probe_trial_round42','--name',name,'--launch'],
                    cwd=SOURCE,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            row=dict(name=name,task=item['task'],arm=item['arm'],pid=child.pid,log=str(log),
                outcome=str(ROOT/'artifacts/evidence_probe_trials_round42_20261012'/name/'evidence-probe-outcome.json'),phase='started')
            rows.append(row);children.append((child,row));live+=1;save()
        for child,row in children:
            row['live']=child.poll()is None
            if child.poll()is not None:row.update(phase='terminal_no_retry',exit_code=child.returncode)
            path=Path(row['outcome'])
            if path.exists():
                outcome=json.loads(path.read_text());row.update(actual_phase=outcome.get('phase'),
                    reward=outcome.get('effective_official_reward'),cleanup=outcome.get('cleanup_complete'))
        state['pending']=len(pending);save()
        if pending or live:time.sleep(10)
    state.update(phase='terminal_fixed24_no_retry',finished_at=datetime.now(timezone.utc).isoformat());save()


if __name__=='__main__':main()
