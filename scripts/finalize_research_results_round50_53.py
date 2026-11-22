"""Finalize fixed queues without dropping failed or unattempted cells."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import time

ROOT=Path('/cpfs01/pnx/power_agent')
OUT=ROOT/'artifacts/research_result_finalizer_round50_53_20261013.json'


def main():
    if OUT.exists():raise RuntimeError('Preserve once-started finalizer')
    state=dict(pid=os.getpid(),at=datetime.now(timezone.utc).isoformat(),completed={})
    def save():
        temp=OUT.with_suffix('.tmp');temp.write_text(json.dumps(state,indent=2)+'\n');temp.replace(OUT)
    save()
    specs=[('50','informative_reference','scripts.analyze_informative_reference_round50'),
        ('51','opus_coach','scripts.analyze_opus_coach_round51'),
        ('53','opus_coach','scripts.analyze_opus_coach_round51')]
    while True:
        for number,prefix,module in specs:
            if number in state['completed']:continue
            queue=ROOT/f'artifacts/{prefix}_owned_queue_round{number}_20261013.json'
            if not queue.exists():continue
            q=json.loads(queue.read_text())
            if not (q['phase'].startswith('terminal_fixed') or q['phase']=='qualification_failed_preserve_unlaunched'):continue
            result=subprocess.run(['python','-m',module,'--round',number],cwd=ROOT,capture_output=True,text=True)
            state['completed'][number]=dict(queue_phase=q['phase'],analysis_exit_code=result.returncode,
                analysis=str(ROOT/f'artifacts/{prefix}_final_analysis_round{number}_20261013.json'),
                at=datetime.now(timezone.utc).isoformat(),error=result.stderr[-2000:]if result.returncode else None)
            save()
        coordinator=ROOT/'artifacts/opus_coach_confirmation_coordinator_round53_20261013.json'
        if '50'in state['completed'] and '51'in state['completed'] and coordinator.exists():
            phase=json.loads(coordinator.read_text())['phase']
            if ('53'in state['completed'] or phase in ['mechanical_or_teacher_exposure_failure_no_confirmation',
                'pilot_not_qualified_no_confirmation']):
                state.update(phase='all_admitted_work_finalized',confirmation_coordinator_phase=phase,
                    at=datetime.now(timezone.utc).isoformat());save();return
        time.sleep(15)


if __name__=='__main__':main()
