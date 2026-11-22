"""Read saved MH decisions: matched realized pool/index draw, no new actor."""
import json
from pathlib import Path
from datetime import datetime, timezone

ROOT=Path('/cpfs01/pnx/power_agent')


def main():
    source=ROOT/'artifacts/single_tail_q35_q36_actual_supervision_round26_20261012.json'
    obs=json.loads(source.read_text());models={}
    for role,m in obs['models'].items():
        rows=[]
        for r in m['queue']['launched_rows']:
            if r['arm']!='mh_other_kappa1' or not r['finished_at']:continue
            actor=r.get('paid_actor_record')or{};kernel=actor.get('selection')or{}
            if kernel.get('kind')!='one_uniform_anchor_other_index_MH_step':continue
            # Score=0 accepts the exact same saved always-other proposal with
            # probability1. This recomputes a controller choice, not a tail.
            neutral=kernel['proposal'];selected=actor['selected_role']
            assert selected==(kernel['proposal']if kernel['accepted']else kernel['initial'])
            rows.append(dict(task=r['task'],effective_reward=r['effective_official_reward'],
                score=kernel['score'],log_ratio=kernel['log_ratio'],log_uniform=kernel['log_uniform'],
                initial=kernel['initial'],proposal=kernel['proposal'],selected=selected,
                neutral_score0_selected_same_realized_pool=neutral,
                frozen_critic_changes_actual_selected_index=selected!=neutral,
                known_encoder_seconds=(r.get('frozen_encoder_billing')or{}).get('known_encoder_seconds'),
                outcome=r['outcome']))
        models[role]=dict(finalized_decisions=len(rows),critic_changed_selected_indices=sum(
            r['frozen_critic_changes_actual_selected_index']for r in rows),rows=rows)
    result=dict(at=datetime.now(timezone.utc).isoformat(),source=str(source),source_at=obs['at'],
        actor_API_VM_calls=0,models=models,
        scope='Exact saved-pool/controller-choice diagnostic only. A deployed scorer-free policy could change elapsed time, queue interaction and resource-conditioned tail law; original official rewards are not new neutral-arm rewards.',
        next_intervention='Freeze a future resource-compatible neutral or single-random-anchor arm before independent outcomes; do not claim critic causal contribution from this heldout improvement alone.')
    path=ROOT/'artifacts/actual_MH_neutral_decision_audit_round28_20261012.json'
    path.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({role:{k:v for k,v in m.items()if k!='rows'}for role,m in models.items()},indent=2))


if __name__=='__main__':main()
