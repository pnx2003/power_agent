"""Track exact official question coverage for the twelve required audio groups."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'third_party/ClawArena/ClawArena-Team/src'))
from scripts.queue_skills_tuning_round416 import read, write
from scripts.shared_endpoint_actor_reservations import process_live
from clawarena_team.scoring.report import collect_scenario_metadata

RUN = ROOT / 'artifacts/claw_audio_completion_round438_20261031'
MASTER = ROOT / 'artifacts/eight_node_round428_20261030'
DATA = ROOT / 'third_party/ClawArena/ClawArena-Team/data/clawarena-team/scenarios'


def inspect():
    jobs = [j for j in read(MASTER / 'registration.json')['jobs']
            if j['kind'] in ['audio433', 'audio437']]
    master = read(MASTER / 'status.json')
    groups = []
    for job in jobs:
        folder = Path(job['folder'])
        tasks = read(Path(job['campaign']) / 'plan.json')['tasks']['clawarena']
        expected = {task: {q['id'] for q in read(DATA / task / 'questions.json')} for task in tasks}
        rows, _ = collect_scenario_metadata([folder / 'runs']) if (folder / 'runs').exists() else ([], None)
        complete = {}
        partial = []
        for row in rows:
            task = row['scenario_id']
            if task not in expected:
                continue
            actual = [q['id'] for q in row['rounds']]
            if len(actual) == len(expected[task]) and set(actual) == expected[task]:
                complete[task] = len(actual)
            else:
                partial.append(task)
        terminal = read(folder / 'terminal.json')
        active = master.get('active', {}).get(job['id'], {})
        groups.append(dict(id=job['id'], policy=job['policy'],
            completed_scenarios=len(complete), planned_scenarios=len(tasks),
            completed_rounds=sum(complete.values()), planned_rounds=sum(map(len, expected.values())),
            missing_scenarios=sorted(set(tasks) - set(complete)), partial_scenarios=partial,
            official_pipeline_finished=terminal.get('phase') == 'finished',
            live_coordinator=process_live(active.get('pid')), role=active.get('role'),
            finished=len(complete) == len(tasks) and terminal.get('phase') == 'finished'))
    result = dict(at=time.time(), phase='finished' if all(g['finished'] for g in groups) else 'running',
        groups=groups, finished_groups=sum(g['finished'] for g in groups), total_groups=len(groups),
        completed_scenarios=sum(g['completed_scenarios'] for g in groups),
        planned_scenarios=sum(g['planned_scenarios'] for g in groups),
        completed_rounds=sum(g['completed_rounds'] for g in groups),
        planned_rounds=sum(g['planned_rounds'] for g in groups),
        master_live=process_live(master.get('pid')), needs_attention=master.get('needs_attention', []))
    write(RUN / 'coverage.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    previous = None
    while True:
        result = inspect()
        summary = {k: v for k, v in result.items() if k not in ['groups', 'at']}
        if summary != previous:
            print(json.dumps(dict(at=result['at'], **summary)), flush=True)
            previous = summary
        if not args.watch or result['phase'] == 'finished':
            break
        time.sleep(120)
