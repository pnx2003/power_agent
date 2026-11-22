"""Prepare source-NCE feasibility and public first-head inputs; never fit/encode.

Both data sources retain successful trials. A source-class zero means drawn
from all, not failed. Uses only local parquets and public exclusion instructions.
"""
import json
import os
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path('/cpfs01/pnx/power_agent')
DATA = ROOT / 'data/terminal_training_trajectories_20261005/allenai__tmax-sft'
ALL = DATA / 'skill_tax_20260505_2.2k_combined_balanced_thinking_all/train-00000-of-00001.parquet'
PLUS = DATA / 'skill_tax_20260505_2.2k_combined_balanced_thinking_only_success/train-00000-of-00001.parquet'
OUT = ROOT / 'artifacts/tmax_success_density_ratio_round27_20261012'


def norm(text):
    return re.sub(r'\s+', ' ', text).strip()


def minimal_row(row, index):
    messages = row['messages']
    first_user = next(m['content'] for m in messages if m['role'] == 'user')
    instruction = first_user.removeprefix('Please solve this task:\n\n').strip()
    head_index = next(i for i, m in enumerate(messages) if m['role'] == 'assistant')
    head = messages[head_index]
    public_head = dict(reasoning_content=head.get('reasoning_content') or '',
                       content=head.get('content') or '',
                       tool_calls=[dict(name=c['function']['name'], arguments=c['function']['arguments'])
                                   for c in (head.get('tool_calls') or [])])
    metadata = row['metadata']
    return dict(row=index, task=metadata['task'], trial_name=metadata['trial_name'],
                run_id=metadata['run_id'], source_model=metadata['source_model'],
                instruction=instruction, normalized_instruction=norm(instruction),
                head=public_head, head_message_index=head_index,
                pre_head_noninitial_observation_count=sum(m['role'] == 'tool' for m in messages[:head_index]))


def read(path):
    records = []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=32):
        for row in batch.to_pylist():
            records.append(minimal_row(row, len(records)))
    return records


def main():
    for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY'):
        os.environ.pop(key, None)
    OUT.mkdir(exist_ok=True)
    positives = read(PLUS)
    reference = read(ALL)
    positive_map = {r['trial_name']: r for r in positives}
    all_map = {r['trial_name']: r for r in reference}
    assert len(positive_map) == len(positives) and len(all_map) == len(reference)
    missing = sorted(set(positive_map) - set(all_map))
    differences = []
    for trial, p in positive_map.items():
        if trial not in all_map:
            continue
        a = all_map[trial]
        changed = [k for k in ['task', 'run_id', 'source_model', 'instruction', 'head', 'head_message_index'] if p[k] != a[k]]
        if changed:
            differences.append(dict(trial_name=trial, fields=changed))
    assert not missing and not differences
    # Public source exclusions only: no verifier or heldout actor artifact read.
    exclusions = []
    original = json.loads((ROOT / 'artifacts/paired_training_cohort16_protocol_20261011.json').read_text())
    for r in original['rows']:
        p = Path(r['task_path']) / 'instruction.md'
        exclusions.append(dict(task=r['task'], scope=r['split'], public_instruction=norm(p.read_text()), source=str(p)))
    future_receipt = ROOT / 'artifacts/tmax_independent_next8_source_round27_20261012.json'
    future = json.loads(future_receipt.read_text())
    assert future['download_completed'] and future['original_first16_names_unchanged']
    assert future['task_rewards_read'] is False and len(future['names']) == 8
    for name, path in zip(future['names'], future['public_instruction_paths']):
        p = Path(path)
        assert p.parent.name == name
        exclusions.append(dict(task=name, scope='future_independent_validation',
                               public_instruction=norm(p.read_text()), source=str(p)))
    benchmark = [(p.parent.name, norm(p.read_text())) for p in (ROOT.parent / 'terminal-bench-2-1/tasks').glob('*/instruction.md')]
    bytask = defaultdict(list)
    for r in reference:
        bytask[r['task']].append(r)
    # Exact-instruction duplicates share a source-validation split, including
    # transitive task groups if one task has more than one instruction string.
    parent = {t: t for t in bytask}
    def find(t):
        while parent[t] != t:
            parent[t] = parent[parent[t]]
            t = parent[t]
        return t
    def union(a, b):
        parent[find(b)] = find(a)
    instruction_tasks = defaultdict(list)
    for task, rows in bytask.items():
        for text in {r['normalized_instruction'] for r in rows}:
            instruction_tasks[text].append(task)
    for tasks in instruction_tasks.values():
        for t in tasks[1:]:
            union(tasks[0], t)
    task_records = []
    direct_excluded = set()
    for task, rows in bytask.items():
        texts = {r['normalized_instruction'] for r in rows}
        heads = {json.dumps(r['head'], sort_keys=True, ensure_ascii=False) for r in rows}
        positive_rows = [r for r in rows if r['trial_name'] in positive_map]
        member_heads = {json.dumps(r['head'], sort_keys=True, ensure_ascii=False) for r in positive_rows}
        other_heads = {json.dumps(r['head'], sort_keys=True, ensure_ascii=False) for r in rows if r['trial_name'] not in positive_map}
        plus_counts = Counter(json.dumps(r['head'], sort_keys=True, ensure_ascii=False) for r in positive_rows)
        all_counts = Counter(json.dumps(r['head'], sort_keys=True, ensure_ascii=False) for r in rows)
        empirical_head_TV = (.5 * sum(abs(plus_counts[h]/len(positive_rows) - all_counts[h]/len(rows))
                                        for h in all_counts) if positive_rows else None)
        reasons = []
        for e in exclusions:
            exact = any(t == e['public_instruction'] for t in texts)
            contained = any(min(len(t), len(e['public_instruction'])) > 80 and
                            (t in e['public_instruction'] or e['public_instruction'] in t) for t in texts)
            if task == e['task'] or exact or contained:
                reasons.append(dict(exclusion_task=e['task'], scope=e['scope'],
                                    exact_id=task == e['task'], exact_text=exact, contained_text=contained))
        for name, text in benchmark:
            exact = text in texts
            contained = any(min(len(t), len(text)) > 80 and (t in text or text in t) for t in texts)
            if exact or contained:
                reasons.append(dict(exclusion_task=name, scope='TB89', exact_text=exact, contained_text=contained))
        if reasons:
            direct_excluded.add(task)
        task_records.append(dict(task=task, first_reference_row=rows[0]['row'],
            all_trials=len(rows), positive_trials=len(positive_rows),
            nonmember_trials=len(rows)-len(positive_rows),
            source_classes_defined=bool(positive_rows), all_positive=len(positive_rows)==len(rows),
            unique_public_instructions=len(texts), unique_initial_heads=len(heads),
            unique_positive_initial_heads=len(member_heads),
            unique_nonmember_initial_heads=len(other_heads),
            initial_heads_shared_by_members_and_nonmembers=len(member_heads & other_heads),
            empirical_source_initial_head_TV=empirical_head_TV,
            duplicate_head_trials=len(rows)-len(heads), direct_exclusion_reasons=reasons))
    excluded_components = {find(t) for t in direct_excluded}
    for t in task_records:
        t['excluded'] = find(t['task']) in excluded_components
        t['exclusion_propagated_from_same_instruction'] = t['excluded'] and t['task'] not in direct_excluded
    eligible_tasks = [t for t in task_records if not t['excluded'] and t['source_classes_defined']]
    grouped = defaultdict(list)
    for r in eligible_tasks:
        grouped[find(r['task'])].append(r)
    groups = sorted(grouped.values(), key=lambda g: min(r['first_reference_row'] for r in g))
    group_rows = []
    for i, group in enumerate(groups):
        split = 'source_validation' if (i+1) % 5 == 0 else 'source_training'
        item = dict(group=i, tasks=[t['task'] for t in group], split=split,
                    first_reference_row=min(t['first_reference_row'] for t in group),
                    all_trials=sum(t['all_trials'] for t in group),
                    positive_trials=sum(t['positive_trials'] for t in group),
                    task_statistics=group)
        group_rows.append(item)
        for t in group:
            t.update(source_group=i, split=split)
    task_lookup = {r['task']: r for r in eligible_tasks}
    # Full original untruncated public strings; token prefixes applied only in
    # the separately authorized future encoding step, never to membership join.
    features, weak_sources = [], []
    for r in reference:
        if r['task'] not in task_lookup:
            continue
        t = task_lookup[r['task']]
        feature_id = 'tmax/all-row' + str(r['row'])
        features.append(dict(feature_id=feature_id, source_group=t['source_group'],
            split=t['split'], task=r['task'], original_reference_row=r['row'],
            first_head_message_index=r['head_message_index'],
            sections=dict(instruction=r['instruction'],
                initial_head=json.dumps(r['head'], ensure_ascii=False, sort_keys=True)),
            no_future_observation_used=True, exact_resource_state=None))
        # Equal group weight, equal task weight within each exact instruction
        # component, then each source gets half; overlap intentionally remains.
        tasks_in_group=len(group_rows[t['source_group']]['tasks'])
        common=1/len(groups)/tasks_in_group
        weak_sources.append(dict(feature_id=feature_id, source_class=0,
            source='all_reference_including_author_success',
            weight=common/2/t['all_trials'], split=t['split'], source_group=t['source_group']))
        if r['trial_name'] in positive_map:
            weak_sources.append(dict(feature_id=feature_id, source_class=1,
                source='author_success_subset', weight=common/2/t['positive_trials'],
                split=t['split'], source_group=t['source_group']))
    (OUT / 'public_first_head_features.jsonl').write_text(''.join(json.dumps(x, ensure_ascii=False)+'\n' for x in features))
    (OUT / 'source_labels_not_rewards.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in weak_sources))
    public_counts = dict(all_trials=len(reference), success_trials=len(positives),
        all_tasks=len(bytask), positive_defined_tasks=sum(t['source_classes_defined'] for t in task_records),
        no_positive_tasks=sum(not t['source_classes_defined'] for t in task_records),
        all_positive_tasks=sum(t['all_positive'] for t in task_records),
        positive_and_nonmember_tasks=sum(0<t['positive_trials']<t['all_trials'] for t in task_records),
        initial_head_diverse_tasks=sum(t['unique_initial_heads']>1 for t in task_records),
        positive_defined_and_initial_head_diverse_tasks=sum(t['source_classes_defined'] and t['unique_initial_heads']>1 for t in task_records),
        task_ids_with_multiple_instructions=sum(t['unique_public_instructions']>1 for t in task_records),
        instructions_shared_across_task_ids=sum(len(tasks)>1 for tasks in instruction_tasks.values()),
        unique_normalized_instructions=len(instruction_tasks),
        excluded_task_ids=sum(t['excluded'] for t in task_records),
        eligible_task_ids=len(eligible_tasks), eligible_instruction_groups=len(groups),
        eligible_unique_trial_inputs=len(features), source_class_examples=len(weak_sources),
        source_training_groups=sum(g['split']=='source_training' for g in group_rows),
        source_validation_groups=sum(g['split']=='source_validation' for g in group_rows),
        source_training_tasks_with_members_and_nonmembers=sum(t['split']=='source_training' and 0<t['positive_trials']<t['all_trials'] for t in eligible_tasks),
        source_validation_tasks_with_members_and_nonmembers=sum(t['split']=='source_validation' and 0<t['positive_trials']<t['all_trials'] for t in eligible_tasks),
        eligible_source_distinguishable_tasks=sum(t['empirical_source_initial_head_TV']>1e-12 for t in eligible_tasks),
        eligible_source_training_distinguishable_tasks=sum(t['split']=='source_training' and t['empirical_source_initial_head_TV']>1e-12 for t in eligible_tasks),
        eligible_source_validation_distinguishable_tasks=sum(t['split']=='source_validation' and t['empirical_source_initial_head_TV']>1e-12 for t in eligible_tasks),
        shared_feature_ids_with_both_source_classes=sum(r['source_class']==1 for r in weak_sources),
        first_head_with_preceding_tool_observation=sum(r['pre_head_noninitial_observation_count']>0 for r in reference))
    protocol = dict(at=datetime.now(timezone.utc).isoformat(), phase='prepared_no_encoding_no_fit',
        actor_calls=0, encoder_calls=0, model_fit=False, downloads=0,
        heldout_public_instructions_read_for_exclusion=True, heldout_actor_outputs_read=False,
        files=dict(all=str(ALL), positive=str(PLUS), features=str(OUT/'public_first_head_features.jsonl'),
                   weak_source_labels=str(OUT/'source_labels_not_rewards.jsonl')),
        membership_join=dict(key='exact trial_name, with task/run_id/model/instruction/head equality',
                             missing_in_all=missing, differing_public_fields=differences),
        actual_counts=public_counts, source_exclusions=exclusions,
        future_source_reservation=dict(indices=list(range(16,24)),
            actual_task_ids_known_locally=True, names=future['names'], source_receipt=str(future_receipt),
            status='Actual8 original Harbor names/public instructions excluded before any NCE encoding or fit; not guessed SFT correspondence.',
            exclusion_gate=True, encoder_fit_authorized=False),
        task_statistics=task_records, source_groups=group_rows,
        target='log q_author-success(initial_head|task)/p_teacher-all(initial_head|task), balanced source priors per task; not official R and not current-guide Q',
        loss='Equal instruction-group weight, equal task weight inside duplicate-instruction component; each task source gets1/2; mean(source BCE) + .01/2 ||theta||². No removal of positive rows from all.',
        density_identity='D*=q_plus/(q_plus+p_all); logit D*=log(q_plus/p_all). If source membership M is a valid subset indicator, q_plus/p_all=P_all(M=1|h,t)/P_all(M=1|t); direct membership BCE has a different logit target.',
        potential=dict(logit='phi(h)+a_task; phi(h)=beta+theta.e(h)',
            nuisance_intercept='Separate unpenalized intercept per training task, sum(a_task)=0 for identifiability; beta unpenalized, theta fixedL2 .01. Intercepts cancel within-task ranking.',
            empty_positive_task='q_plus undefined: excluded from conditional ratio fit, not labeled failure.',
            all_positive_task='q_plus=p_all: retained zero-density-ratio controls, no manufactured contrasts.'),
        split='Eligible exact-instruction connected groups ordered by first occurrence in all parquet; groups4,9,14,... (zero-based) sourcevalidation. All duplicated trial/source copies and all heads from group stay in one split.',
        validation='One fixed fit only, no hyperparam/search. Macro within-task source-AUC over two source lists with deliberate positive overlap, report ties/all-positive and original coverage. Unseen task nuisance intercept cannot be estimated from validation source labels. No claim of calibrated heldout success probability.',
        rendering=dict(boundary='First assistant message, before first tool execution, even complete/empty legal responses retained.',
            allowlist=['original first public user instruction after exact wrapper removal','first assistant reasoning_content','first assistant content','function name and arguments of first assistant tool calls'],
            forbidden=['trial/run/model/task IDs in encoder text','author source membership','subsequent tool output','later reasoning or artifact','official verifier result'],
            segment_token_caps=dict(instruction=2048, initial_head=4096), total_token_cap=8192,
            truncation='Fixed prefix per segment; record per-segment exact raw/kept counts and input IDs when encoding is authorized.',
            headers=['Original public instruction:\n','First assistant response before any tool execution:\n']),
        encoder=dict(model='/cpfs01/models/Qwen/Qwen3-Embedding-4B', local_files_only=True,
            trainable=False, pooling='last nonpadding token', padding='left', dtype='bfloat16',
            attention='sdpa', normalize='L2 float32', batch_size=2, physical_gpu=1,
            GPU_gate='At least24GiB free; existing scorer service remains running, wait180sec if insufficient.',
            deduplicate='Embed each unique rendered public input once, reuse exact vectors for both source copies; no hashes.'),
        estimated_resources=dict(API_calls=0, actor_VM_calls=0, parameter_count_trainable='2560 slope + globalbeta + trainingtask intercepts only; no actor training',
            previous_60row_K1_embedding_seconds=6.7358932960778475,
            linear_row_only_lower_anchor_seconds=len(features)*6.7358932960778475/60,
            expected_walltime='Several minutes to tens of minutes depending actual first-head length/attention; tokenizer-only length statistics needed before a tighter estimate. This linear anchor is not a guarantee.',
            previous_peak_local_GPU_GiB=8.16039752960205,
            local_embedding_array_bytes=len(features)*2560*4,
            monetary_cost='No model API billing, GPU walltime/energy and memory are real local costs, USD unknown not zero.'),
        limits=['Weak source learning, not outcome calibration.',
            'Teacher27B policy/resources/success-selection differ from Q35/Q36 guide current candidates and pi_H budgets.',
            'Task intercept removes task-only normalizer in ranking but cannot guarantee global representation generalizes; finite two sources include identical examples with both class labels.',
            'Public instruction exact/contained exclusion is not semantic decontamination.',
            'Do not deploy or tune on existing heldout; future independent fair-cost test requires preexcluded source groups.'])
    (OUT / 'protocol.json').write_text(json.dumps(protocol, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    print(json.dumps(dict(protocol=str(OUT/'protocol.json'), counts=public_counts)))


if __name__ == '__main__':
    main()
