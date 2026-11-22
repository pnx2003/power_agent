"""Admit only the prospectively specified identical-source teacher confirmation."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import time

ROOT=Path('/cpfs01/pnx/power_agent')
OUT=ROOT/'artifacts/action_prefill_confirmation_coordinator_round57_20261013.json'


def main():
    if OUT.exists():
        raise RuntimeError('Preserve once-started coordinator')
    state=dict(pid=os.getpid(),phase='waiting_fixed24_pilot',at=datetime.now(timezone.utc).isoformat(),
        intent=str(ROOT/'artifacts/action_prefill_confirmation_intent_before_pilot_finish_round57_20261013.json'))
    def save():
        temp=OUT.with_suffix('.tmp');temp.write_text(json.dumps(state,indent=2)+'\n');temp.replace(OUT)
    save()
    while True:
        q=json.loads((ROOT/'artifacts/action_prefill_owned_queue_round56_20261013.json').read_text())
        if q['phase']=='terminal_fixed24':break
        if q['phase']=='qualification_failed_preserve_unlaunched':
            state.update(phase='mechanical_or_teacher_exposure_failure_no_confirmation');save();return
        time.sleep(10)
    subprocess.run(['python','-m','scripts.analyze_action_prefill_round56'],cwd=ROOT,check=True)
    analysis=json.loads((ROOT/'artifacts/action_prefill_final_analysis_round56_20261013.json').read_text())
    primary=analysis['prefill_vs_DIRECT'];secondary=analysis['prefill_vs_THINK']
    state.update(pilot_primary=primary,pilot_secondary=secondary,
        pilot_all_charge_verified=analysis['all_charge_verified'],pilot_all_cleaned=analysis['all_cleaned'])
    valid=True
    for row in q['rows']:
        outcome=json.loads(Path(row['outcome']).read_text())
        valid &= outcome.get('original_exception') is None and (outcome.get('official_execution')or{}).get('valid') is True
    promising=(primary['wins']>primary['losses']+primary['unknown_pairs']
        and secondary['wins']>secondary['losses']+secondary['unknown_pairs']
        and analysis['all_charge_verified']
        and analysis['all_cleaned'] and valid and primary['unknown_pairs']==0 and secondary['unknown_pairs']==0)
    if not promising:
        state['phase']='pilot_not_qualified_no_confirmation';save();return
    subprocess.run(['python','-m','scripts.prepare_action_prefill_confirmation_round57'],cwd=ROOT,check=True)
    source=ROOT/'artifacts/action_prefill_actor_source_round57_20261013'
    with (ROOT/'logs/action_prefill_queue_round57_20261013.launcher.log').open('x')as log:
        child=subprocess.Popen(['/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python','-m','scripts.queue_action_prefill_round57'],
            cwd=source,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    state.update(phase='fixed96_identical_confirmation_launched',queue_pid=child.pid,
        at=datetime.now(timezone.utc).isoformat());save()


if __name__=='__main__':main()
