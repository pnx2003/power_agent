"""Once-only paired native actors; first cell qualifies transport/publication."""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path('/cpfs01/pnx/power_agent')
SOURCE=ROOT/'artifacts/opus_coach_actor_source_round51_20261013'
OUT=ROOT/'artifacts/opus_coach_owned_queue_round51_20261013.json'


def main():
    if OUT.exists():raise RuntimeError('Do not redraw attempted cells')
    manifest=json.loads((SOURCE/'driver-manifest.json').read_text())
    rows=[]
    for item in manifest['trials']:
        config=json.loads(Path(item['configuration']).read_text());directory=Path(config['trials_dir'])/config['trial_name']
        if directory.exists():raise RuntimeError('A registered trial already exists')
        rows.append(dict(name=item['name'],task=item['task'],arm=item['arm'],seed=item['seed'],
            outcome=str(directory/'direct-action-outcome.json'),phase='registered'))
    pending=list(rows);children=[];qualification=pending.pop(0)
    state=dict(pid=os.getpid(),phase='operational_qualification',rows=rows,
        started_at=datetime.now(timezone.utc).isoformat(),qualification=qualification['name'],reward_not_a_gate=True,retry=False)
    def save():
        state['pending_cells']=len(pending)
        temp=OUT.with_suffix('.tmp');temp.write_text(json.dumps(state,indent=2)+'\n');temp.replace(OUT)
    def launch(row):
        log=ROOT/'logs'/(row['name']+'.log')
        with log.open('x')as stream:
            child=subprocess.Popen([sys.executable,'-m','scripts.run_opus_coach_trial_round51','--name',row['name'],'--launch'],
                cwd=SOURCE,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        row.update(pid=child.pid,log=str(log),phase='driver_started',live=True);children.append((child,row));save()
    save();launch(qualification);qualified=False
    while True:
        for child,row in children:
            path=Path(row['outcome'])
            if path.exists():
                r=json.loads(path.read_text());row.update(actual_phase=r.get('phase'),reward=r.get('effective_official_reward'),
                    cleanup=r.get('cleanup_complete'),physical_output_matches_charge=r.get('physical_output_matches_charge'),
                    exception=r.get('original_exception'),public_oracle=r.get('public_oracle'))
            row['live']=child.poll()is None
            if not row['live']:row['exit_code']=child.returncode
        if not qualified and not qualification['live']:
            p=Path(qualification['outcome']);r=json.loads(p.read_text())if p.exists()else{}
            ok=(r.get('phase')=='native_trial_finalized'and r.get('original_exception')is None
                and r.get('cleanup_complete')is True and r.get('physical_output_matches_charge')is True
                and (r.get('official_execution')or{}).get('valid')is True
                and any(x.get('feedback_visible') for x in (r.get('opus_coach')or{}).get('records',[])))
            state['qualification_operational_passed']=ok
            if not ok:state['phase']='qualification_failed_preserve_unlaunched';save();return
            qualified=True;state['phase']='fixed32_running'
        active=sum(row['live']for _,row in children)
        while qualified and pending and active<8:
            launch(pending.pop(0));active+=1
        save()
        if qualified and not pending and all(not row['live']for _,row in children):break
        time.sleep(10)
    state.update(phase='terminal_fixed32',finished_at=datetime.now(timezone.utc).isoformat());save()


if __name__=='__main__':main()
