"""Keep the joint evidence current while the three registered queues run."""
from datetime import datetime,timezone
import json
from pathlib import Path
import os
import sys
import time

ROOT=Path('/cpfs01/pnx/power_agent');sys.path[:0]=[str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
from scripts import summarize_prefix_value_study_round128 as summary
from scripts import audit_prefix_value_mechanism_round128 as mechanism
from scripts.render_prefix_value_report_round132 import render
from scripts.analyze_local_prefix_value_round137 import analyze as analyze_local
from scripts.shared_endpoint_actor_reservations import process_live
ART=ROOT/'artifacts'
TAGS=['qwen35_prefix_value_round127_20261016','qwen35_prefix_value_full_round128_20261016','qwen35_prefix_native_baseline_round129_20261016']
STATE=ART/'prefix_value_study_watcher_round129_20261016.json'

def main():
    cycle=0
    while True:
        cycle+=1
        state=dict(pid=os.getpid(),cycle=cycle,at=datetime.now(timezone.utc).isoformat(),phase='running')
        try:
            summary.main()
            result=json.loads((ART/'prefix_value_study_round128_20261016.json').read_text())
            analyze_local(result)
            state.update(terminal_trials=result['terminal_trials'],planned_trials=result['planned_trials'])
            if cycle%5==1 or result['terminal_trials']==result['planned_trials']:mechanism.main()
            queues=[json.loads((ART/('tb21_queue_'+tag+'.json')).read_text()) for tag in TAGS]
            controllers_live=any(process_live(q['pid']) for q in queues)
            workers_live=any(process_live(r.get('pid')) for q in queues for r in q['rows'])
            settled=not controllers_live and not workers_live
            state.update(execution_settled=settled,report='reports/prefix_value_validation_round128_20261016.md')
            render(result,settled=settled)
            if result['terminal_trials']==result['planned_trials']:
                if settled:state['phase']='all_trials_terminal'
                else:state['phase']='waiting_final_process_exits'
            elif not controllers_live:state['phase']='coordinators_ended_before_completion'
        except json.JSONDecodeError as error:
            state.update(phase='retry_live_snapshot',message=str(error))
        temporary=STATE.with_suffix('.tmp');temporary.write_text(json.dumps(state,indent=2)+'\n');temporary.replace(STATE)
        if state['phase'] in ['all_trials_terminal','coordinators_ended_before_completion']:return
        time.sleep(45)

if __name__=='__main__':main()
