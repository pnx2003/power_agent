"""Construct public features first, then separately join known outcomes for description."""
import json
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
from scripts.read_public_progress_features import SCHEMA,extract_progress,controller_features,read_midpoint_pair

ROOT=Path('/cpfs01/pnx/power_agent')
OUT=ROOT/'artifacts/public_progress_value_inputs_round26_20261012'
INITIAL=ROOT/'artifacts/paired_selection_training_20261012'
MID=ROOT/'artifacts/paired_midpoint_collection_L8192_endpoint_refill1_round25_20261012'

def lines(path):return [json.loads(line) for line in path.read_text().splitlines()]
def dump(path,data):path.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')

def main():
    OUT.mkdir(exist_ok=True)
    # features.jsonl contains no official outcomes. These are the existing
    # completed eligible training-pair inventory, not reward-selected subsets.
    pairs=lines(INITIAL/'features.jsonl')
    assert len(pairs)==30 and all(p['split']=='training' for p in pairs)
    rows=[];coverage=[]
    for pair in pairs:
        shared=pair['selection_time_resources']
        for role in (0,1):
            head=pair['heads'][role]
            assert head['role']==role
            controller=shared.get('head_barrier_controller_resources')
            controller=controller[role] if isinstance(controller,list) else None
            if controller is None:
                controller=shared.get('primary_prefix_controller_resources' if role==0 else 'secondary_prefix_controller_resources')
            budget=shared['branch_resource_states'][role]
            rows.append(dict(feature_id=pair['feature_id']+f'/publicprogress/boundary0/role{role}',
                parent_pair_feature_id=pair['feature_id'],task=pair['task'],model=pair['model'],
                resource_stratum=pair['resource_stratum'],branch_role=role,boundary=0,
                planned_task_weight=1/8,planned_branch_weight=1/16,
                source_snapshot=str(INITIAL/'features.jsonl'),
                progress=extract_progress(pair['public_initial_prefix']['turns'],head['raw_response'],False),
                resources=dict(original_total_limit=shared['original_token_limit'],
                    actual_branch_used=budget['used'],target_common_remaining_tokens=budget['remaining'],
                    actual_branch_absolute_limit=budget['limit'],
                    common_commit_remaining_seconds=shared['common_remaining_seconds'],
                    original_absolute_deadline=shared['common_absolute_deadline'],
                    head_cap=shared['head_cap'],controller=controller_features(controller),
                    native_HostConfig=shared.get('primary_resources' if role==0 else 'secondary_resources')),
                target_scope='Initial paired proposal pi_H; common head-cost remainder; auxiliary after-both serial grading.'))
            directory=Path(pair['source_directory']) if role==0 else Path(pair['source_directory'])/'secondary'
            snapshot=directory/'agent/pre_tool_value_prefixes.jsonl'
            selected=[r for r in lines(snapshot) if r['boundary_meaningful_action_batches']==4] if snapshot.exists() else []
            assert len(selected)<=1
            coverage.append(dict(pair=pair['feature_id'],role=role,boundary4_present=bool(selected)))
            if not selected:continue
            record=selected[0]
            assert record['branch_role']==role and not record['hidden_verifier_read'] and record['scorer_present'] is False
            raw=record['current_raw_pre_tool_response'];r=record['returned_budget']
            assert raw.get('extra',{}).get('generation_status')=='complete'
            assert r['remaining']==r['limit']-r['used']
            progress=extract_progress(record['input_public_history'],raw,
                record['local_exact_state'].get('pending_completion_before_argument'))
            assert progress['completed_tool_batches']==4
            rows.append(dict(feature_id=pair['feature_id']+f'/publicprogress/boundary4/role{role}',
                parent_pair_feature_id=pair['feature_id'],task=pair['task'],model=pair['model'],
                resource_stratum=pair['resource_stratum'],branch_role=role,boundary=4,
                planned_task_weight=1/8,planned_branch_weight=1/16,source_snapshot=str(snapshot),progress=progress,
                resources=dict(original_total_limit=shared['original_token_limit'],actual_branch_used=r['used'],
                    actual_branch_absolute_limit=r['limit'],target_branch_local_remaining_tokens=r['remaining'],
                    capture_remaining_seconds=record['remaining_seconds'],
                    original_absolute_deadline=record['original_absolute_deadline'],
                    controller=controller_features(record['controller_resources']),
                    native_HostConfig=shared.get('primary_resources' if role==0 else 'secondary_resources')),
                target_scope='Initial paired pi_H continuation; branch-local remaining budget at K4, not common midpoint budget or solo promotion.'))
    mid_dirs=[]
    for model in ('Q36','Q35'):
        directory=MID/f'tmax-piM-L8192-c19-{model.lower()}-endpointrefill1-round25-20261012'
        mid_dirs.append((model,directory))
        rows.extend(read_midpoint_pair(directory,'task_000000_c19dda5b',model))
    # Feature definitions and all features persisted before accessing labels.
    feature_path=OUT/'features.jsonl'
    feature_path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    dump(OUT/'schema.json',SCHEMA)
    feature_construction_finished=datetime.now(timezone.utc).isoformat()
    known={r['feature_id']:r for r in lines(INITIAL/'labels.jsonl')}
    mid_known={}
    for model,directory in mid_dirs:
        collection=json.loads((directory/'collection.json').read_text())
        validity=collection['midpoint_pair_validity']
        assert validity['valid'] is True
        for role in (0,1):mid_known[f'mid-c19-{model}-role{role}']=validity['supervised_labels'][role]
    labels=[]
    for row in rows:
        if row['resource_stratum']=='L8192_piM':reward=mid_known[row['feature_id']]
        else:
            pair_label=known[row['parent_pair_feature_id']]
            reward=pair_label['primary_official_reward' if row['branch_role']==0 else 'secondary_official_reward']
        labels.append(dict(feature_id=row['feature_id'],official_reward=reward,
            use='Post-construction descriptive join only; not an input, no fit, no feature selection.'))
    (OUT/'labels.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in labels))
    counts=Counter((r['model'],r['resource_stratum'],r['boundary']) for r in rows)
    grouped={}
    for row in rows:
        if row['boundary']!=4:continue
        key=(row['model'],row['resource_stratum'],row['task'])
        grouped.setdefault(key,{})[row['branch_role']]=row
    distinctions=[]
    for key,roles in grouped.items():
        if set(roles)!={0,1}:continue
        a,b=roles[0],roles[1]
        differences=[name for name in a['progress'] if a['progress'][name]!=b['progress'][name]]
        structural=[name for name in differences if name in ('executed_command_records','command_family_counts',
            'observed_output_cue_counts','last_observed_output_cue_counts','pending_completion_before',
            'actual_pending_completion_turns','actual_timeout_turns','actual_terminal_turns')]
        distinctions.append(dict(model=key[0],stratum=key[1],task=key[2],
            differing_public_progress_fields=differences,
            differing_structural_progress_fields=structural,
            structural_public_progress_distinct=bool(structural)))
    c19=[r for r in rows if r['task']=='task_000000_c19dda5b']
    byid={r['feature_id']:r['official_reward'] for r in labels}
    compact=[]
    for r in c19:
        p=r['progress'];budget=r['resources']
        compact.append(dict(feature_id=r['feature_id'],model=r['model'],stratum=r['resource_stratum'],boundary=r['boundary'],role=r['branch_role'],
            commands=p['executed_command_records'],pending=p['pending_completion_before'],timeout_turns=p['actual_timeout_turns'],
            command_families=p['command_family_counts'],output_cues=p['observed_output_cue_counts'],
            latest_output_cues=p['last_observed_output_cue_counts'],used=budget['actual_branch_used'],
            remaining_tokens=budget.get('target_common_remaining_tokens',budget.get('target_branch_local_remaining_tokens')),
            remaining_seconds=budget.get('capture_remaining_seconds',budget.get('common_commit_remaining_seconds')),
            post_construction_official_reward=byid[r['feature_id']]))
    summary=dict(at=datetime.now(timezone.utc).isoformat(),feature_construction_finished_before_label_read=feature_construction_finished,
        feature_file=str(feature_path),label_file=str(OUT/'labels.jsonl'),schema_file=str(OUT/'schema.json'),
        existing_initial_pairs=30,completed_mid_pairs=2,mid_independent_task_groups=1,
        rows=len(rows),inventory=[dict(model=k[0],stratum=k[1],boundary=k[2],rows=v)for k,v in counts.items()],
        initial_boundary4_present=sum(r['boundary4_present']for r in coverage),
        initial_eligible_role_snapshots=60,initial_original_planned_role_snapshots=64,
        invalid_official_initial_pairs_not_used=2,
        boundary4_same_task_both_role_comparisons=distinctions,
        coverage=coverage,c19_concrete_table=compact,
        supported=['Native recorded timeout/pending/terminal flags','Executed command record counts and command-family intent',
            'Literal public output error/test/package/OCR cues after removing prompt command echoes',
            'Current complete raw-response action intent before its tools execute',
            'Immutable charged tokens/actual remaining deadline/controller limits and counts',
            'Common pi_M midpoint token target derived from both immutable used ledgers at P0'],
        unsupported=SCHEMA['unsupported'],
        distinction='At K0 there are no executed tools/outputs: structural history progress is zero. K4 supplies distinct errors, commands and pending flags. These are complementary deterministic summaries of public text, not proof of predictive improvement over embeddings.',
        resource_target_difference='Initial pi_H K4 uses each branch local remaining tokens. pi_M K4 has each bridge cap floor(b0/2), charges both bridges and then gives common bMid. L8192 pi_H heads H4096; L131072 heads H8192. Model, stratum, proposal and grading/waiting law must not be pooled silently.',
        limitation='c19 midpoint has one task and four branches across two separate priors; post-construction label contrast is a case description, not validation or a causal feature certificate. K4 coverage has survival/length selection, missing not zero.',
        design_chronology='Descriptive feature schema created after known historical outcomes; no preregistration claim. Lexical patterns fixed without outcome fitting or metric-based selection.',
        actor_calls=0,encoder_calls=0,VM_calls=0,fitted=False,heldout_read=False,threshold_search=False)
    dump(OUT/'report.json',summary)
    print(json.dumps(dict(output=str(OUT/'report.json'),rows=len(rows),mid_task_groups=1,boundary4=summary['initial_boundary4_present'],actor_calls=0,fitted=False)))

if __name__=='__main__':main()
