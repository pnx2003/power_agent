"""Freeze the new training-only pi_M target before any midpoint labels."""
import copy,json
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path('/cpfs01/pnx/power_agent')
PARENT=ROOT/'artifacts/paired_training_cohort16_initial_head_barrier_L8192_protocol_20261012.json'
OUTPUT=ROOT/'artifacts/paired_training_cohort8_midpoint_piM_L8192_protocol_20261012.json'
SNAPSHOT=ROOT/'artifacts/paired_midpoint_piM_collection_source_round25_20261012'
def main():
    if OUTPUT.exists():
        print(json.dumps(dict(protocol=str(OUTPUT),already_frozen=True,actor_calls=0)));return
    parent=json.loads(PARENT.read_text())
    p=copy.deepcopy(parent)
    files=['paired_guide_collection.py','paired_head_barrier_collection.py','paired_midpoint_barrier_collection.py','paired_midpoint_charge_collection.py']
    SNAPSHOT.mkdir(parents=True,exist_ok=True)
    for name in files:(SNAPSHOT/name).write_bytes((ROOT/'power_agent'/name).read_bytes())
    p.update(at=datetime.now(timezone.utc).isoformat(),protocol_parent=str(PARENT),protocol_version='round25_midpoint_piM_L8192_v1',
        trial_namespace=str(ROOT/'artifacts/paired_midpoint_collection_L8192_round25_20261012'),
        collection_source_snapshot=str(SNAPSHOT),collection_source_files=files,
        boundary_decision='Fixed K4 pi_M target frozen before any NEW midpoint actor or label. Previous initial-head high/low training outcomes were already observed; this is not a pre-observation claim for those runs.',
        candidate_selection='All original eight training rows in unchanged order; one pair per separate model/group. First launch, only after root review, is c19 for both models; no automatic retry.',
        label_target='Native paused branch pre-tool state at K4 under capped pi_M bridge, then original guide with common positive bMid and inherited deadline. Dual auxiliary tails are officially graded only after both actors stop; not solo-promotion reward.',
        learning_rule='No fit or deployment authorized by this protocol; eligibility requires independently recomputed midpoint validity. Missing midpoint means supervised null, never zero; genuine official model0 and ties remain valid.',
        midpoint_protocol=dict(initial_capture_batches=0,midpoint_action_batches=4,
            action_count_rule='Frozen native action_counts(state.turns): nonempty command batches, independent of public observation length',
            M='floor(b0/2)',b0='L-P-cX-cY-O',d='All actual returned RPC tokens after head commit through the paid complete K4 response, including partial/redraw costs',
            bMid='b0-dX-dY',bridge_absolute_limit='initial_used_i+M',tail_absolute_limit='mid_used_i+bMid',
            positive_bMid_required=True,scorer_returned_tokens=0,deadline_reset=False,counter_reset=False,
            pause_law='Await each owned native pause before arrival; wait for peer; independently settle pause and resume in finally',
            missing_law='Complete empty-command heads and complete empty-command K4 responses remain legal native samples/arrivals; no redraw. Native terminal or budget/controller/deadline/cancellation/control failure that prevents a positive K4 commit records supervised null and all costs.',
            target_law='Paired waiting/unpause followed by after-both-actors serial official grading; external network/time not frozen and solo transport unproved'),
        fixed_seed=2026101991,secondary_seed_offset=104729,
        model_priors=[dict(role='Q36',model='openai/Qwen/Qwen3.6-35B-A3B',tokenizer='/cpfs01/pnx/models/Qwen/Qwen3.6-35B-A3B'),dict(role='Q35',model='openai/Qwen/Qwen3.5-35B-A3B',tokenizer='/cpfs01/models/Qwen/Qwen3.5-35B-A3B')],
        required_native_control_proof=str(ROOT/'artifacts/paired_midpoint_native_control_round24_correct_cache_20261012/report.json'),
        required_offline_control_proof=str(ROOT/'artifacts/paired_midpoint_barrier_offline_20261012.json'),
        required_cancellation_proof=str(ROOT/'artifacts/midpoint_pause_cancellation_fixed_independent_review_20261012.json'),
        actor_calls_started_by_this_script=0,head_fitted=False,midpoint_labels_observed=False,
        first_pilot_task=p['rows'][0]['task'],next_step='Code/offline review only now; await root implementation review before the two first-task model pilots. No heldout actors or labels.')
    p.update(resource_stratum='L8192_piM_K4_training_only',pilot_scope='All eight existing training groups remain planned; first c19 pair per separate prior is pipeline validation only. No heldout actor or label is authorized/read.',fit_permission_scope='Task-group eligibility alone is insufficient. Require actual paid initial heads, native K4 prefix/RPC charges, bridge and positive common bMid limits/deadline, owned pause+resume/control evidence, both actor stops and actual completed official labels; missing becomes null, genuine model0 remains0.',fit_claim_scope='Separate auxiliary paired-grading continuation target Q at actual common bMid/deadline/controller state under pi_M. No solo-promotion, L131072 deployment gain or heldout-performance certificate.',resource_decision='Root fixed K4 common-resource pi_M bridge for all original eight training groups after initial-head high/low outcomes were already observed, but before any NEW midpoint actor/label. This is a distinct training target, not a favorable-task subset.',cost_scope='P once + both complete head costs + all two bridge returned-token costs + explicit scorer O0 + both auxiliary tail costs, including prefill/cache/output, setup/fork/pause/wait walltime and original absolute deadline. P+cX+cY+dX+dY+one tail<=8192 is an arithmetic ceiling, not a proved solo deployment law or gain; actual dual tails may exceed8192. VM/USD unpriced costs remain unknown.')
    if 'metadata_clarification' in p:p['inherited_parent_metadata_clarification']=p.pop('metadata_clarification')
    for r in p['rows']:
        r.update(actor_labels_observed=None,previous_initial_head_labels_may_be_observed=True,midpoint_labels_observed=False,fit_target='Auxiliary paired-grading Q at actual K4 common bMid under pi_M only',resource_stratum='L8192_piM_K4')
    OUTPUT.write_text(json.dumps(p,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(protocol=str(OUTPUT),source=str(SNAPSHOT),training_groups=len(p['rows']),actor_calls=0)))
if __name__=='__main__':main()
