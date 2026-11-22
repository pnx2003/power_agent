"""Prepare fixed heldout membership and admission code; never starts actors."""
import ast
import json
from pathlib import Path
import sys
from datetime import datetime,timezone

ROOT=Path('/cpfs01/pnx/power_agent')
SOURCE=ROOT/'artifacts/single_tail_fair_budget_source_round26_20261012'
sys.path[:0]=[str(SOURCE),str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
from scripts.single_tail_fair_budget_support import validate_public_inputs,native_proof
from scripts.single_tail_fair_budget_queue_support import pilot_gate

OUT=ROOT/'artifacts/single_tail_fair_budget_fixed24_queue_prepare_round26_20261012.json'


def main():
    manifest=json.loads((SOURCE/'driver-manifest.json').read_text());protocol=json.loads((SOURCE/'protocol.json').read_text())
    revision=json.loads((ROOT/'artifacts/single_tail_group_selection_seed_revision_round26_20261012.json').read_text())
    assert revision['passed']and revision['policy_source_bytes_unchanged']and revision['c19_launched_configurations_unchanged']
    rows=[]
    for group in protocol['rows']:
        for arm in protocol['arms']:
            item=next(r for r in manifest['trials']if r['task']==group['task']and r['arm']==arm)
            cfg,task,inputs=validate_public_inputs(manifest,item)
            expected=2026102601+104729*group['public_instruction_group']
            assert cfg['agent']['kwargs']['selection_seed']==expected
            assert cfg['agent']['kwargs']['sampling_seed']==2026102691
            assert cfg['agent']['kwargs']['total_token_limit']==8192
            assert task.config.agent.timeout_sec==600
            assert item['split']=='heldout'and item['fit_allowed']is False
            proof=native_proof(manifest,cfg)
            assert proof['ready']
            directory=Path(cfg['trials_dir'])/cfg['trial_name']
            if directory.exists():raise RuntimeError('Heldout namespace already started; no config rewriting or replay')
            rows.append(dict(name=item['name'],task=item['task'],arm=arm,split='heldout',fit_allowed=False,
                public_instruction_group=group['public_instruction_group'],task_weight=.125,
                endpoint=manifest['endpoint'],reserved_slots=item['reserved_slots'],
                configuration=item['configuration'],trial=str(directory),selection_seed=expected,
                native_public_input_preflight=inputs,corrected_native_proof=proof,
                argv_after_root_review=['/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python',
                    str(SOURCE/'scripts/run_single_tail_fair_budget_trial.py'),'--name',item['name'],'--launch']))
    assert len(rows)==24 and len({r['task']for r in rows})==8
    for filename in ['queue_single_tail_fair_budget_fixed24.py','single_tail_fair_budget_queue_support.py']:
        ast.parse((ROOT/'scripts'/filename).read_text())
    result=dict(at=datetime.now(timezone.utc).isoformat(),phase='concrete_fixed24_queue_prepared_not_launched',passed=True,
        source_manifest=str(SOURCE/'driver-manifest.json'),source_snapshot=str(SOURCE),protocol=str(SOURCE/'protocol.json'),
        seed_revision=str(ROOT/'artifacts/single_tail_group_selection_seed_revision_round26_20261012.json'),
        rows=rows,fixed_tasks=8,fixed_trials=24,owned_fairdriver_process_limit=4,actual_shared_endpoint_slot_cap=4,
        method_slots=2,control_slots=1,
        capacity_order='Original group/arm order; may temporarily skip a2slot row to admit a queued1slot guide under atomic shared capacity; no outcomes consulted',
        pilot_gate=pilot_gate(),pilot_reward_threshold_used=False,automatic_retry=False,
        admission_handoff='Atomic parent reservation, live child held at stdin, claim adopted to childPID, then exec unchanged reviewed driver',
        pause_rule='Concrete terminal pilot gate fault or actual scorer/cleanup/official infrastructure fault pauses future admission; already-live actors continue; retained costs and raw labels preserved',
        original_midpoint_priority='Only live original queue with strict own-task native-ready Q35 waiter retains2 future slots; after it finishes or no waiter ready, fair queue may occupy all4 slots',
        queue_launch_argv_after_root_review=['/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python','-m','scripts.queue_single_tail_fair_budget_fixed24','--launch'],
        actor_launch_authorized=False,heldout_actor_calls=0,VM_calls=0,heldout_labels_read=False,
        randomization_scope='One prespecified arithmetic group rule, no label-based balancing/seedsearch; fixed realization is not the uniform-anchor expectation or guaranteed gain')
    OUT.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(artifact=str(OUT),passed=True,trials=24,pilot_gate=result['pilot_gate']['phase'],heldout_actor_calls=0,VM_calls=0)))


if __name__=='__main__':main()
