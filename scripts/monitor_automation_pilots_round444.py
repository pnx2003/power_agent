"""Advance a bounded, paired development pilot only when accuracy improves."""
import fcntl
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.queue_skills_tuning_round416 import read, write

RUN = ROOT / 'artifacts/automationbench_phase_precision_round444_20261031'
QUEUE = ROOT / 'artifacts/automationbench_round439_20261031'


def compare(base, candidate, names):
    return dict(n=len(names), base_passed=sum(base[t]['passed'] for t in names),
        candidate_passed=sum(candidate[t]['passed'] for t in names),
        base_mean=sum(base[t]['score'] for t in names) / len(names),
        candidate_mean=sum(candidate[t]['score'] for t in names) / len(names))


def qualifies(result):
    return (result['candidate_passed'] > result['base_passed']
            and result['candidate_mean'] >= result['base_mean'])


def run():
    with (RUN / 'monitor.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            reg = read(QUEUE / 'registration.json')
            base_arm = next(a for a in reg['arms'] if a['name'] == 'base')
            base = {t['name']: t for t in read(Path(base_arm['folder']) / 'selected_results.json').get('tasks', [])}
            candidates = [a for a in reg['arms'] if a.get('pilot_family') == 'phase_precision444'
                          and a.get('pilot_gate') != 'confirmation_rejected']
            summaries = {}
            for arm in candidates:
                selected = {t['name']: t for t in read(Path(arm['folder']) / 'selected_results.json').get('tasks', [])}
                names = arm['smoke_tasks']
                if set(names) <= selected.keys() & base.keys():
                    summaries[arm['name']] = compare(base, selected, names)
            write(RUN / 'pilot_status.json', dict(at=time.time(), completed=summaries,
                planned_per_candidate=24, gate='Strict passes must exceed base; mean partial score must not fall.'))
            if len(summaries) == len(candidates) and candidates:
                eligible = [name for name, result in summaries.items() if qualifies(result)]
                winner = max(eligible, key=lambda name: (summaries[name]['candidate_passed'],
                    summaries[name]['candidate_mean'], name == 'main_v3')) if eligible else None
                for arm in candidates:
                    arm['pilot_gate'] = 'accepted' if arm['name'] == winner else 'rejected'
                    arm['paused'] = arm['name'] != winner
                    if arm['name'] == winner and reg.get('confirmation_tasks445'):
                        arm['tasks'] = arm['smoke_tasks'] + reg['confirmation_tasks445']
                reg['primary_main'] = winner
                write(QUEUE / 'registration.json', reg)
                write(RUN / 'decision.json', dict(at=time.time(), winner=winner, summaries=summaries,
                    full_run_started_only_if_improved=True, base_rerun=False,
                    provenance='Development selection on24 public tasks; full results remain exploratory.'))
                return
            time.sleep(30)


if __name__ == '__main__':
    run()
