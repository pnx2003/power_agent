"""Six once-only original policy baselines; shared endpoint admission applies."""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path('/cpfs01/pnx/power_agent')
SOURCE=ROOT/'artifacts/public_oracle_actor_source_round46b_20261012'
OUT=ROOT/'artifacts/public_oracle_owned_queue_round46b_20261012.json'


def main():
    if OUT.exists():raise RuntimeError('Preserve once-attempted baselines')
    manifest=json.loads((SOURCE/'driver-manifest.json').read_text());rows=[];children=[]
    state=dict(pid=os.getpid(),phase='fixed6_running',started_at=datetime.now(timezone.utc).isoformat(),rows=rows,retry=False)
    def save():
        temp=OUT.with_suffix('.tmp');temp.write_text(json.dumps(state,indent=2)+'\n');temp.replace(OUT)
    for item in manifest['trials']:
        config=json.loads(Path(item['configuration']).read_text());directory=Path(config['trials_dir'])/config['trial_name']
        if directory.exists():raise RuntimeError('Attempted cell cannot be redrawn')
        log=ROOT/'logs'/(item['name']+'.log')
        with log.open('x')as stream:
            child=subprocess.Popen([sys.executable,'-m','scripts.run_public_oracle_trial_round46b','--name',item['name'],'--launch'],
                cwd=SOURCE,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        row=dict(name=item['name'],task=item['task'],seed=item['seed'],arm='baseline',pid=child.pid,
            log=str(log),outcome=str(directory/'public-oracle-outcome.json'),live=True)
        rows.append(row);children.append((child,row));save()
    while True:
        for child,row in children:
            row['live']=child.poll()is None
            p=Path(row['outcome'])
            if p.exists():
                d=json.loads(p.read_text());row.update(actual_phase=d.get('phase'),reward=d.get('effective_official_reward'),
                    cleanup=d.get('cleanup_complete'),physical_output_matches_charge=d.get('physical_output_matches_charge'))
            if not row['live']:row['exit_code']=child.returncode
        save()
        if all(not row['live']for row in rows):break
        time.sleep(10)
    state.update(phase='terminal_fixed6',finished_at=datetime.now(timezone.utc).isoformat());save()


if __name__=='__main__':main()
