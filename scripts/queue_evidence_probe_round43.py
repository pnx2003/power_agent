"""Corrected eight targeted actors, every original control retained, one lifecycle gate."""
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path('/cpfs01/pnx/power_agent')
SOURCE=ROOT/'artifacts/evidence_probe_actor_source_round43_20261012'
OUT=ROOT/'artifacts/evidence_probe_owned_queue_round43_20261012.json'


def live(pid):
    try:return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[0]!='Z'
    except (FileNotFoundError,ProcessLookupError,TypeError):return False


def main():
    if OUT.exists():raise RuntimeError('Preserve this fixed prospective queue')
    proof=json.loads((ROOT/'artifacts/evidence_probe_hook_verification_round43_20261012.json').read_text())
    assert proof['passed']and all(r['actual_Terminus_publication_loop_two_turns']for r in proof['scenarios'])
    manifest=json.loads((SOURCE/'driver-manifest.json').read_text())
    original=json.loads((ROOT/'artifacts/evidence_probe_owned_queue_round42_20261012.json').read_text())
    old={r['name']:r for r in original['rows']}
    rows=[];pending=[];children=[]
    for item in manifest['trials']:
        configuration=json.loads(Path(item['configuration']).read_text())
        directory=Path(configuration['trials_dir'])/configuration['trial_name']
        row=dict(name=item['name'],task=item['task'],arm=item['arm'],
            outcome=str(directory/'evidence-probe-outcome.json'),
            execution_source_snapshot=item['execution_source_snapshot'],driver_module=item['driver_module'],
            existing_control_reference=bool(item['reuse_existing_control']),phase='registered')
        if item['reuse_existing_control']and item['name']in old:
            before=old[item['name']];row.update(pid=before['pid'],log=before['log'],phase='original_control_retained')
            if not Path(row['outcome']).exists()and not live(row['pid']):
                raise RuntimeError('An original control ended without a result; audit it, do not silently rerun')
        else:
            if directory.exists():raise RuntimeError('A fresh cell was already attempted')
            pending.append(row)
        rows.append(row)
    qualification=next(r for r in pending if r['arm']=='targeted'and r['task']==manifest['qualification_task'])
    pending.remove(qualification)
    state=dict(pid=__import__('os').getpid(),phase='operational_qualification_running',started_at=datetime.now(timezone.utc).isoformat(),
        source=str(SOURCE),rows=rows,retry=False,qualification_name=qualification['name'],
        qualification_reward_not_a_gate=True,original_controls_not_redrawn=True)
    def save():
        state['pending_new_cells']=len(pending)
        temporary=OUT.with_suffix('.tmp');temporary.write_text(json.dumps(state,indent=2)+'\n');temporary.replace(OUT)
    def launch(row):
        log=ROOT/'logs'/(row['name']+'.log')
        with log.open('x')as stream:
            child=subprocess.Popen([sys.executable,'-m',row['driver_module'],'--name',row['name'],'--launch'],
                cwd=row['execution_source_snapshot'],stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        row.update(pid=child.pid,log=str(log),phase='fresh_driver_started')
        children.append((child,row));save()
    def inspect(row):
        row['actual_driver_live']=live(row.get('pid'))
        path=Path(row['outcome'])
        if path.exists():
            result=json.loads(path.read_text());row.update(actual_phase=result.get('phase'),
                reward=result.get('effective_official_reward'),cleanup=result.get('cleanup_complete'),
                physical_output_matches_charge=result.get('physical_output_matches_charge'),
                original_exception=result.get('original_exception'))
            return result
        return None
    save();launch(qualification)
    # All previously unstarted controls finish under their original R42 code.
    for row in list(pending):
        if row['arm']!='targeted':pending.remove(row);launch(row)
    qualified=False
    while True:
        for row in rows:inspect(row)
        result=inspect(qualification)
        if not qualified and not qualification['actual_driver_live']:
            operational=(result is not None and result.get('phase')=='native_trial_finalized'
                and result.get('original_exception')is None and result.get('cleanup_complete')is True
                and result.get('physical_output_matches_charge')is True
                and (result.get('official_execution')or{}).get('valid')is True)
            if not operational:
                state.update(phase='qualification_failed_preserve_unlaunched_cells',qualification_operational_passed=False)
                save();return
            qualified=True;state.update(phase='corrected_fixed_eight_running',qualification_operational_passed=True)
        own_live=sum(child.poll()is None for child,row in children)
        while qualified and pending and own_live<8:
            row=pending.pop(0);launch(row);own_live+=1
        for child,row in children:
            if child.poll()is not None:row['exit_code']=child.returncode
        save()
        if qualified and not pending and all(not row['actual_driver_live']for row in rows):break
        time.sleep(10)
    state.update(phase='terminal_corrected24_comparisons',finished_at=datetime.now(timezone.utc).isoformat());save()


if __name__=='__main__':main()
