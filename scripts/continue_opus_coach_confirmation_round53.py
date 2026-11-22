"""Admit only the prospectively specified identical-source teacher confirmation."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import time

ROOT=Path('/cpfs01/pnx/power_agent')
OUT=ROOT/'artifacts/opus_coach_confirmation_coordinator_round53_20261013.json'


def main():
    if OUT.exists():
        raise RuntimeError('Preserve once-started coordinator')
    state=dict(pid=os.getpid(),phase='waiting_fixed32_pilot',at=datetime.now(timezone.utc).isoformat(),
        intent=str(ROOT/'artifacts/opus_coach_confirmation_intent_before_pilot_finish_round53_20261013.json'))
    def save():
        temp=OUT.with_suffix('.tmp');temp.write_text(json.dumps(state,indent=2)+'\n');temp.replace(OUT)
    save()
    while True:
        q=json.loads((ROOT/'artifacts/opus_coach_owned_queue_round51_20261013.json').read_text())
        if q['phase']=='terminal_fixed32':break
        if q['phase']=='qualification_failed_preserve_unlaunched':
            state.update(phase='mechanical_or_teacher_exposure_failure_no_confirmation');save();return
        time.sleep(10)
    subprocess.run(['python','-m','scripts.analyze_opus_coach_round51'],cwd=ROOT,check=True)
    analysis=json.loads((ROOT/'artifacts/opus_coach_final_analysis_round51_20261013.json').read_text())
    primary=analysis['coached_DIRECT_vs_original_THINK'];secondary=analysis['visible_coach_vs_paid_withheld']
    state.update(pilot_primary=primary,pilot_secondary=secondary,operative_visible=analysis['operative_visible_teachers'],
        pilot_all_charge_verified=analysis['all_charge_verified'],pilot_all_cleaned=analysis['all_cleaned'])
    valid=True
    for row in q['rows']:
        outcome=json.loads(Path(row['outcome']).read_text())
        valid &= outcome.get('original_exception') is None and (outcome.get('official_execution')or{}).get('valid') is True
    promising=(primary['wins']>primary['losses']+primary['unknown_pairs']
        and secondary['wins']>secondary['losses']+secondary['unknown_pairs']
        and analysis['operative_visible_teachers']>=6 and analysis['all_charge_verified']
        and analysis['all_cleaned'] and valid and primary['unknown_pairs']==0 and secondary['unknown_pairs']==0)
    if not promising:
        state['phase']='pilot_not_qualified_no_confirmation';save();return
    subprocess.run(['python','-m','scripts.prepare_opus_coach_confirmation_round53'],cwd=ROOT,check=True)
    source=ROOT/'artifacts/opus_coach_actor_source_round53_20261013'
    with (ROOT/'logs/opus_coach_queue_round53_20261013.launcher.log').open('x')as log:
        child=subprocess.Popen(['/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python','-m','scripts.queue_opus_coach_round53'],
            cwd=source,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    state.update(phase='fixed64_identical_confirmation_launched',queue_pid=child.pid,
        at=datetime.now(timezone.utc).isoformat());save()


if __name__=='__main__':main()
