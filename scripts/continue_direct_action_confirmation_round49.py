"""Finish fixed pilot; admit the preset identical replication only if promising."""
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import time

ROOT=Path('/cpfs01/pnx/power_agent')
OUT=ROOT/'artifacts/direct_action_confirmation_coordinator_round49_20261012.json'


def main():
    if OUT.exists():raise RuntimeError('Preserve once-started confirmation coordinator')
    state=dict(pid=__import__('os').getpid(),phase='waiting_fixed_R48_pilot',at=datetime.now(timezone.utc).isoformat(),
        prescribed_seeds=[2026104811,2026104812],no_protocol_or_task_tuning=True)
    def save():
        temp=OUT.with_suffix('.tmp');temp.write_text(json.dumps(state,indent=2)+'\n');temp.replace(OUT)
    save()
    while True:
        q=json.loads((ROOT/'artifacts/direct_action_owned_queue_round48_20261012.json').read_text())
        if q['phase']=='terminal_fixed18':break
        if q['phase']=='qualification_failed_preserve_unlaunched':
            state['phase']='pilot_mechanical_failure_no_confirmation';save();return
        time.sleep(10)
    subprocess.run(['python','-m','scripts.analyze_direct_action_round48'],cwd=ROOT,check=True)
    analysis=json.loads((ROOT/'artifacts/direct_action_final_analysis_round48_20261012.json').read_text())
    pairs=analysis['package_vs_original_thinking']
    lower_net=pairs['wins']-pairs['losses']-pairs['unknown_pairs']
    state.update(pilot_comparison=pairs,pilot_all_charge_verified=analysis['all_charge_verified'],
        pilot_all_cleaned=analysis['all_cleaned'],conservative_net_wins=lower_net)
    if lower_net<=0 or not analysis['all_cleaned']:
        state['phase']='pilot_not_promising_no_confirmation';save();return
    subprocess.run(['python','-m','scripts.prepare_direct_action_confirmation_round49'],cwd=ROOT,check=True)
    source=ROOT/'artifacts/direct_action_actor_source_round49_20261012'
    log=ROOT/'logs/direct_action_owned_queue_round49_20261012.log'
    with log.open('x')as stream:
        child=subprocess.Popen(['/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python','-m','scripts.queue_direct_action_round49'],
            cwd=source,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    state.update(phase='fixed36_identical_confirmation_launched',queue_pid=child.pid,source=str(source),
        started_at=datetime.now(timezone.utc).isoformat());save()


if __name__=='__main__':main()
