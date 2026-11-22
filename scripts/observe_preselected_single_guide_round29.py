"""Read the five new guides plus three reused guides; no model or SDK calls."""
from datetime import datetime, timezone
from pathlib import Path
import json

from scripts.observe_fair_single_tail_round26 import read, trial
from scripts.shared_endpoint_actor_reservations import process_live

ROOT = Path('/cpfs01/pnx/power_agent')


def usage_sum(rows):
    keys = ('input_tokens', 'output_tokens', 'cache_tokens')
    return {key: sum(r.get('known_reported_subtotals_lower_bounds', {}).get(key, 0)
                     for r in rows) for key in keys}


def observe():
    queuepath = ROOT / 'artifacts/single_guide_preselected_q36_once_queue_round29_20261012.json'
    queue = read(queuepath)
    new = [trial(r) for r in queue['rows'] if r.get('pid')]
    reused = []
    for row in queue['reused_original_guides']:
        item = trial(dict(row, pid=None, phase='reused_original_primary_fullguide'))
        item['new_actor_trial'] = False
        reused.append(item)
    effective = reused + new
    finalized = [r for r in effective if r['finished_at']]
    valid = [r for r in finalized if r['effective_official_reward'] is not None]
    original = read(ROOT / 'artifacts/single_tail_q36_fixed24_queue_round26_20261012.json')
    baseline = [trial(r) for r in original['rows'] if r['arm'] == 'full_guide']
    registry = read(ROOT / 'artifacts/shared_endpoint_actor_reservations_20261011.json')
    claims = [{k: r[k] for k in ('endpoint', 'owner_pid', 'slots', 'job', 'kind')}
              for r in registry['reservations'] if process_live(r['owner_pid'])]
    slots = {e: sum(r['slots'] for r in claims if r['endpoint'] == e)
             for e in sorted({r['endpoint'] for r in claims})}
    score_complete = len(finalized) == 8 and len(valid) == 8
    reward_sum = sum(r['effective_official_reward'] for r in valid)
    baseline_sum = sum(r['effective_official_reward'] for r in baseline
                       if r['effective_official_reward'] is not None)
    report = dict(
        at=datetime.now(timezone.utc).isoformat(), model_API_VM_calls_from_observer=0,
        source_config_or_actor_changes=0, queue_path=str(queuepath),
        parent_pid=queue['pid'], parent_live=process_live(queue['pid']),
        queue_phase=queue['phase'], queue_updated_at=queue.get('updated_at'),
        admission_blocker=queue.get('admission_blocker'),
        fixed_task_count=8, reused_original_count=3, new_trial_count=5,
        new_admitted_count=len(new), new_finalized_count=sum(bool(r['finished_at']) for r in new),
        new_model_RPC_started_count=sum(r['started_requests'] > 0 for r in new),
        actual_rows=new, reused_rows=reused,
        effective_fixed8_summary=dict(finalized=len(finalized), valid=len(valid),
            unknown_finalized=len(finalized)-len(valid), pending=8-len(finalized),
            full_passes=sum(r['effective_official_reward'] == 1 for r in valid),
            valid_reward_sum=reward_sum,
            valid_reward_mean=reward_sum/len(valid) if valid else None,
            final_fixed8_reward_mean=reward_sum/8 if score_complete else None,
            original_base_reward_sum=baseline_sum,
            final_fixed8_reward_difference=(reward_sum-baseline_sum)/8 if score_complete else None),
        effective_arm_reported_token_lowerbounds=usage_sum(effective),
        incremental_new5_reported_token_lowerbounds=usage_sum(new),
        original_base8_reported_token_lowerbounds=usage_sum(baseline),
        effective_arm_usage_missing_responses=sum(r['missing_usage_responses'] for r in effective),
        effective_arm_unfinished_requests=sum(r['requests_without_retained_response'] for r in effective),
        combined_live_reservations=claims, combined_reserved_slots_by_endpoint=slots,
        actual_model_active_is_not_reserved_slots=True,
        model_VM_USD_unknown=True,
        interpretation='Label-seen exploratory cost ablation; three prior guides reused once. '
                       'Pending is not zero. Effective-arm cost includes reused guides; '
                       'incremental global expense includes only five new attempts. '
                       'No scorer causal effect or same-pool counterfactual claim.')
    path = ROOT / 'artifacts/preselected_single_guide_actual_supervision_round29_20261012.json'
    path.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(artifact=str(path), at=report['at'], parent_live=report['parent_live'],
        phase=report['queue_phase'], summary=report['effective_fixed8_summary'], slots=slots,
        new_rows=[dict(task=r['task'], pid=r['pid'], live=r['process_live'],
                      stage=r['actual_stage'], RPC=[r['started_requests'], r['retained_responses']],
                      reward=r['effective_official_reward'], cleanup=r['cleanup_complete'])
                  for r in new],
        incremental_tokens=report['incremental_new5_reported_token_lowerbounds']), indent=2))


if __name__ == '__main__':
    observe()
