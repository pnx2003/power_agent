"""Offline evaluation of frozen public choices, separate from oracle coverage."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from scripts.run_tb21_v71_action_pool_power import PILOT_TASKS


def summarize(job, baseline):
    manifest=json.loads((job/'public_candidate_manifest.json').read_text())
    tasks=[]
    total_output=0
    for task, entries in manifest.items():
        attempts={}
        for entry in entries:
            result_path=job/entry['trial_name']/'result.json'
            if not result_path.exists():
                continue
            result=json.loads(result_path.read_text())
            if not result.get('finished_at'):
                continue
            agent=result.get('agent_result') or {}
            reward=((result.get('verifier_result') or {}).get('rewards') or {}).get('reward')
            tokens=agent.get('n_output_tokens') or 0
            total_output += tokens
            attempts[entry['candidate_id']]=dict(reward=reward, output_tokens=tokens,
                exception=(result.get('exception_info') or {}).get('exception_type'))
        selection_path=job/'public_selection'/(task+'.json')
        if not selection_path.exists():
            continue
        choice=json.loads(selection_path.read_text())
        selected=attempts.get(choice['selected_candidate'])
        if selected is None:
            continue
        total_output += choice['selection_output_tokens']
        tasks.append(dict(task=task, selected=selected, attempts=attempts,
            selection_status=choice['status'],
            full2=baseline.get(task),
            oracle_coverage=any(a['reward']==1 for a in attempts.values()),
            selection_output_tokens=choice['selection_output_tokens'],
            frozen_choice=str(selection_path)))
    scored=[t for t in tasks if t['selected']['reward'] is not None]
    paired=[t for t in scored if not t['selected']['exception'] and t['full2'] is not None]
    new_output=sum(sum(a['output_tokens'] for a in t['attempts'].values())+
                   t['selection_output_tokens'] for t in paired)
    base_output=sum(t['full2']['n_output_tokens'] for t in paired)
    subsets={}
    for name, group in [('diagnostic',[t for t in scored if t['task'] in PILOT_TASKS]),
                        ('random_extra',[t for t in scored if t['task'] not in PILOT_TASKS])]:
        match=[t for t in group if t['full2'] is not None and not t['selected']['exception']]
        subsets[name]=dict(scored_tasks=len(group), selected_passes=sum(t['selected']['reward']==1 for t in group),
                           matched_tasks=len(match), new_matched_passes=sum(t['selected']['reward']==1 for t in match),
                           full2_matched_passes=sum(t['full2']['reward']==1 for t in match))
    return dict(at=datetime.now(timezone.utc).isoformat(), job=str(job),
        expected_tasks=len(manifest), frozen_scored_tasks=len(scored),
        selected_passes=sum(t['selected']['reward']==1 for t in scored),
        oracle_coverage_passes=sum(t['oracle_coverage'] for t in scored),
        selection_losses=[t['task'] for t in scored if t['oracle_coverage'] and t['selected']['reward']!=1],
        matched_tasks=len(paired), new_matched_passes=sum(t['selected']['reward']==1 for t in paired),
        full2_matched_passes=sum(t['full2']['reward']==1 for t in paired),
        new_output_on_matched=new_output, full2_output_on_matched=base_output,
        output_ratio=new_output/base_output if base_output else None,
        all_completed_attempts_plus_available_selection_output=total_output, subsets=subsets, tasks=tasks,
        note='Offline reward analysis AFTER public choice freezing. Oracle coverage is not selected accuracy. '
             'Full2 uses latest scored no-exception trials, excluding historical retries. '
             'New output usage includes returned truncated calls; unreturned cancelled usage remains unknown.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('jobs',nargs='+',type=Path)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    baseline={row['task']:row for row in json.loads(
        Path('artifacts/full2_clean_latest_20261004.json').read_text())['tasks']}
    result=[summarize(job,baseline) for job in args.jobs]
    if args.output:args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps([{k:v for k,v in group.items() if k!='tasks'} for group in result],ensure_ascii=False,indent=2))


if __name__=='__main__':main()
