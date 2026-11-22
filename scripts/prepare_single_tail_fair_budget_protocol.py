"""Prepare the same-budget evaluation plan; never launches actors or VMs."""
import json
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path('/cpfs01/pnx/power_agent')
OUT=ROOT/'artifacts/single_tail_fair_budget_protocol_round26_20261012.json'


def prepare():
    source=json.loads((ROOT/'artifacts/paired_training_cohort16_initial_head_barrier_protocol_20261011.json').read_text())
    ready=json.loads((ROOT/'artifacts/tmax_heldout8_native_readiness_audit_20261011.json').read_text())
    prepared={r['task']:r for r in ready['ready_records']}
    rows=[]
    for row in source['rows']:
        if row['split']!='heldout':continue
        proof=prepared[row['task']]
        assert proof['strict_ready_and_cleaned'] and proof['hidden_tests_absent']
        rows.append(dict(task=row['task'],task_path=row['task_path'],
            public_instruction_group=row['public_instruction_group'],split='heldout',fit_allowed=False,
            task_weight=1/8,cache_record=proof['cache_record'],source_preparation=proof['preparation_manifest']))
    assert len(rows)==8
    protocol=dict(at=datetime.now(timezone.utc).isoformat(),phase='prepared_not_actor_authorized',
        prior='openai/Qwen/Qwen3.5-35B-A3B',endpoint='http://109.22.128.161:18600/v1',
        tokenizer='/cpfs01/models/Qwen/Qwen3.5-35B-A3B',
        guide=str(ROOT/'data/tmax_cohort16_guide_compile_20261011/compiled_experiences.json'),
        weights=str(ROOT/'artifacts/initial_head_potential_selector_frozen_round25_20261012/manifest.json'),
        native_source=str(ROOT/'artifacts/research_action_boundary_v2_source_20261011'),
        controller_source='scripts/prototype_round25_same_slot_single_tail.py',
        adapter_source='power_agent/frozen_initial_head_single_tail.py',
        native_canary=str(ROOT/'artifacts/round26_same_slot_single_tail_native_c19_fixedguide_20261012/report.json'),
        failed_native_canary_preserved=str(ROOT/'artifacts/round26_same_slot_single_tail_native_c19_20261012/report.json'),
        scorer_parity_proof=str(ROOT/'artifacts/initial_head_potential_service_probe_round26_20261012.json'),
        arms=['full_guide','argmax','mh_other_kappa1'],
        method_decision='Always-other symmetric two-state proposal chosen after development labels and independent finite math, before any heldout actor. Exact kappa1, no temperature tune. Correct-sign conditional gain and wrong-sign harm both double relative to uniform proposal with self.',
        prior_draft_arms=['full_guide','argmax','mh_kappa1'],
        prior_draft_actor_calls=0,
        proposal_math=str(ROOT/'artifacts/paid_two_state_flip_mh_independent_review_round26_20261012.json'),
        trial_namespace=str(ROOT/'artifacts/single_tail_fair_budget_round26_20261012'),
        pilot_training_tasks=['task_000000_c19dda5b','task_000000_f8baca82'],
        pilot_use='Transport/billing only, not heldout scoring or model quality proof',
        rows=rows,frozen_seed=2026102691,secondary_seed_offset=104729,selection_seed=2026102601,
        selection_seed_rule='master selection_seed + 104729 * public_instruction_group; same rule in all arms, unused by fullguide/argmax; c19 group0 unchanged',
        selection_seed_revision='Before any heldout actor or label, avoid reinitializing the exact same anchor/acceptance draws for every task. No label-based balancing or seed search; fixed seeds remain a realized pseudorandom experiment, not exact conditional expectations.',
        caps=dict(total_returned_tokens=8192,head_cap=4096,max_reply_tokens=80000,
            block_size=4096,original_agent_seconds=600,sampling_seconds_including_branch_setup=510,
            publication_reserve_seconds=90,meaningful_action_limit=128,repeated_action_limit=8),
        resources='Same original task HostConfig copied to both allocated child slots in every arm; paused parent and idle slot1 reported',
        no_second_environment_tail=True,deadline_reset=False,actor_policy_trained=False,
        decoder_temperature=1.,scorer_temperature=1.,temperature_tuned=False,
        base_compatibility='Historical paired primary has reduced common b and paired waiting; high-budget or different guide bases cannot be used as a full8192 baseline. A matching full-guide control is necessary here.',
        scoring='Original official verifier after actual actor stop. Retain all8 groups and every missing reason. Genuine model0 is a failure; verifier/setup infrastructure invalid stays null, never selectively normalized.',
        cost='Charge all returned head/scorer/one-tail tokens and all RPC input/cache/usage, local encoder load/inference/client queue time, branch/setup time and original absolute deadline. USD/VM unknown not zero.',
        interpretation='Exploratory method chosen on eight training groups; untouched eight heldout groups are a small pilot, not a stable gain certificate.',
        heldout_labels_read=False,heldout_actor_calls=0,VM_calls=0,
        next_step='Review native canary and actor driver; freeze concrete source/arms before pilot and any heldout actors.')
    OUT.write_text(json.dumps(protocol,indent=2)+'\n')
    print(json.dumps(dict(protocol=str(OUT),heldout_tasks=len(rows),phase=protocol['phase'],actor_calls=0)))
    return protocol


if __name__=='__main__':prepare()
