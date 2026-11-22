"""Causal first-tool-batch reader, public extraction and prospective K1 plan.

No encoder, fit, classifier, downloads or outcome metadata. Source membership
is used only after the public feature file is complete, for source coverage.
"""
import json
import os
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import pyarrow.parquet as pq
from scripts.prepare_tmax_success_density_ratio_protocol import ALL, PLUS, OUT as HEAD_OUT
from scripts.tmax_source_ratio_public_renderer import teacher_head

ROOT = Path('/cpfs01/pnx/power_agent')
OUT = ROOT / 'artifacts/tmax_first_action_feedback_plan_round27_20261012'


def first_action_state(messages):
    """Stop at first non-tool after first assistant; never advance to a new head."""
    head_index = next(i for i, m in enumerate(messages) if m['role'] == 'assistant')
    head = messages[head_index]
    calls = head.get('tool_calls') or []
    ids = [c.get('id') for c in calls]
    feedback = []
    indices = []
    for i in range(head_index + 1, len(messages)):
        message = messages[i]
        if message['role'] != 'tool':
            break
        message_ids = message.get('tool_call_ids') or []
        positions = [j for j, call_id in enumerate(ids) if call_id and call_id in message_ids]
        feedback.append(dict(content=message.get('content') or '',
                             matched_call_indices=positions,
                             matched_tool_names=[calls[j]['function']['name'] for j in positions]))
        indices.append(dict(message_index=i, tool_call_ids=message_ids))
    returned_ids = [call_id for m in indices for call_id in m['tool_call_ids']]
    missing_ids = [call_id for call_id in ids if call_id and call_id not in returned_ids]
    unknown_ids = [call_id for call_id in returned_ids if call_id not in ids]
    call_id_missing = any(not call_id for call_id in ids)
    complete = bool(calls) and not call_id_missing and not missing_ids and not unknown_ids
    next_message = messages[head_index + 1] if head_index + 1 < len(messages) else None
    # Actual local four no-call heads are rejected by the public harness. Do
    # not relabel them legal empty commands or claim their intended bash ran.
    rejection = (not calls and next_message is not None and next_message['role'] == 'user'
                 and (next_message.get('content') or '').startswith('Format error: Your last response did not include a `bash` tool call.'))
    if rejection:
        feedback.append(dict(content=next_message['content'], matched_call_indices=[],
                             matched_tool_names=[], feedback_role='public_harness_format_rejection'))
    empty_legal = not calls and not feedback and next_message is None
    state = dict(instruction=next(m['content'] for m in messages if m['role'] == 'user')
                 .removeprefix('Please solve this task:\n\n').strip(),
                 initial_head=json.dumps(teacher_head(head), sort_keys=True, ensure_ascii=False),
                 first_action_feedback=json.dumps(feedback, sort_keys=True, ensure_ascii=False))
    provenance = dict(head_message_index=head_index, immediate_tool_message_indices=[m['message_index'] for m in indices],
                      immediate_harness_rejection_index=head_index + 1 if rejection else None,
                      original_call_ids=ids, original_tool_message_call_ids=[m['tool_call_ids'] for m in indices],
                      stop_message_index=head_index + 1 + len(feedback),
                      first_action_complete_by_exact_call_ids=complete, legal_empty_first_action=empty_legal,
                      first_action_not_executed_format_rejection=rejection,
                      missing_call_ids=missing_ids, unknown_response_call_ids=unknown_ids,
                      call_id_field_missing=call_id_missing, tool_messages=len(indices), tool_calls=len(calls),
                      duplicate_returned_call_ids=len(returned_ids) - len(set(returned_ids)),
                      empty_tool_contents=sum(not m['content'] for m in feedback),
                      first_head_submission_command=any('COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT' in
                           (c['function']['arguments'].get('command') or '') for c in calls),
                      pre_head_tool_message_count=sum(m['role'] == 'tool' for m in messages[:head_index]))
    return state, provenance


def main():
    for key in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'all_proxy', 'ALL_PROXY'):
        os.environ.pop(key, None)
    OUT.mkdir(exist_ok=True)
    old = json.loads((HEAD_OUT / 'protocol.json').read_text())
    task_info = {r['task']: r for r in old['task_statistics']}
    eligible = {r['task']: dict(source_group=r['source_group'], split=r['split'])
                for r in old['task_statistics'] if r['source_classes_defined'] and not r['excluded']}
    counters = Counter()
    tools = Counter()
    bytask = defaultdict(list)
    public_path = OUT / 'public_first_action_features_all.jsonl'
    trials = {}
    with public_path.open('w') as output:
        for batch in pq.ParquetFile(ALL).iter_batches(batch_size=32, columns=['messages', 'metadata']):
            for row in batch.to_pylist():
                sections, stage = first_action_state(row['messages'])
                metadata = row['metadata']
                # Never use has_task_complete/episode/num_turns/etc. as features,
                # eligibility or labels. IDs are kept only as provenance.
                index = counters['all_trials']
                task, trial = metadata['task'], metadata['trial_name']
                selected = task in eligible
                feature = dict(feature_id='tmax/all-row' + str(index), original_reference_row=index,
                    task=task, trial_name=trial, source_model=metadata['source_model'],
                    source_split=eligible.get(task), conditional_source_defined=selected,
                    sections=sections, causal_stage=stage,
                    exact_returned_token_budget=None, exact_wall_time_remaining=None,
                    no_later_assistant_tool_or_final_result_used=True)
                output.write(json.dumps(feature, ensure_ascii=False) + '\n')
                trials[trial] = dict(task=task, row=index, complete=stage['first_action_complete_by_exact_call_ids'],
                                     empty=stage['legal_empty_first_action'])
                key_head = sections['initial_head']
                key_action = json.dumps(json.loads(key_head)['tool_calls'], sort_keys=True, ensure_ascii=False)
                key_feedback = sections['first_action_feedback']
                bytask[task].append(dict(trial=trial, head=key_head, action=key_action,
                                        feedback=key_feedback, K1=(key_head, key_feedback),
                                        complete=stage['first_action_complete_by_exact_call_ids'],
                                        empty=stage['legal_empty_first_action']))
                counters['all_trials'] += 1
                for key in ['first_action_complete_by_exact_call_ids', 'legal_empty_first_action', 'first_action_not_executed_format_rejection',
                            'call_id_field_missing', 'first_head_submission_command']:
                    counters[key] += bool(stage[key])
                    if selected:
                        counters['positive_defined_' + key] += bool(stage[key])
                for key in ['tool_messages', 'tool_calls', 'duplicate_returned_call_ids',
                            'empty_tool_contents', 'pre_head_tool_message_count']:
                    counters[key] += stage[key]
                counters['missing_call_ids'] += len(stage['missing_call_ids'])
                counters['unknown_response_call_ids'] += len(stage['unknown_response_call_ids'])
                if selected:
                    counters['positive_defined_trials'] += 1
                for c in json.loads(key_head)['tool_calls']:
                    tools[c['name']] += 1
    # Public extraction is now frozen before membership/source-label inspection.
    extracted_at = datetime.now(timezone.utc).isoformat()
    positive = set()
    for batch in pq.ParquetFile(PLUS).iter_batches(batch_size=64, columns=['metadata']):
        positive.update(row['metadata']['trial_name'] for row in batch.to_pylist())
    assert positive <= set(trials)
    statistics = []
    for task, rows in bytask.items():
        source = task_info[task]
        member = [r for r in rows if r['trial'] in positive]
        head_counts = Counter(r['head'] for r in rows)
        feedback_per_head = defaultdict(set)
        feedback_per_action = defaultdict(set)
        for r in rows:
            feedback_per_head[r['head']].add(r['feedback'])
            feedback_per_action[r['action']].add(r['feedback'])
        k1all = Counter(r['K1'] for r in rows)
        k1plus = Counter(r['K1'] for r in member)
        k1tv = (.5 * sum(abs(k1plus[key]/len(member) - count/len(rows))
                         for key, count in k1all.items()) if member else None)
        statistics.append(dict(task=task, source_group=source.get('source_group'), split=source.get('split'),
            positive_defined=bool(member), excluded=source['excluded'], trials=len(rows), positive_trials=len(member),
            exact_call_id_complete_trials=sum(r['complete'] for r in rows), legal_empty_trials=sum(r['empty'] for r in rows),
            unique_heads=len(head_counts), unique_actions=len(feedback_per_action),
            unique_feedbacks=len(set(r['feedback'] for r in rows)), unique_K1=len(k1all),
            duplicate_head_trials=len(rows)-len(head_counts), duplicate_K1_trials=len(rows)-len(k1all),
            duplicate_head_groups_with_differing_feedback=sum(len(v)>1 for v in feedback_per_head.values()),
            identical_action_groups_with_differing_feedback=sum(len(v)>1 for v in feedback_per_action.values()),
            empirical_source_K1_TV=k1tv))
    positive_defined = [s for s in statistics if s['positive_defined'] and not s['excluded']]
    def aggregate(rows):
        return dict(tasks=len(rows), trials=sum(s['trials'] for s in rows),
            exact_call_id_complete_trials=sum(s['exact_call_id_complete_trials'] for s in rows),
            legal_empty_trials=sum(s['legal_empty_trials'] for s in rows),
            unique_task_head_inputs=sum(s['unique_heads'] for s in rows),
            unique_task_K1_inputs=sum(s['unique_K1'] for s in rows),
            duplicate_head_trials=sum(s['duplicate_head_trials'] for s in rows),
            duplicate_K1_trials=sum(s['duplicate_K1_trials'] for s in rows),
            tasks_where_feedback_splits_identical_head=sum(s['duplicate_head_groups_with_differing_feedback']>0 for s in rows),
            identical_action_groups_with_differing_feedback=sum(s['identical_action_groups_with_differing_feedback'] for s in rows),
            source_K1_distinguishable_tasks=sum(s['empirical_source_K1_TV'] is not None and s['empirical_source_K1_TV']>1e-12 for s in rows))
    report = dict(at=datetime.now(timezone.utc).isoformat(), public_extraction_completed_at=extracted_at,
        source_membership_join_after_public_extraction=True, source_labels_are_not_rewards=True,
        actor_calls=0, encoder_calls=0, fits=0, downloads=0, full_trajectory_outcome_metadata_used=False,
        files=dict(public_features=str(public_path), original_all=str(ALL), original_success=str(PLUS)),
        counters=dict(counters), first_action_tool_names=dict(tools), all=aggregate(statistics),
        positive_defined=aggregate(positive_defined),
        source_training=aggregate([s for s in positive_defined if s['split']=='source_training']),
        source_validation=aggregate([s for s in positive_defined if s['split']=='source_validation']),
        task_statistics=statistics,
        input_count_scope='K1 count fields denote first-response feedback inputs: executed first action or actual public format rejection; not every input is an executed action.',
        unsupported=['No recorded exact token budget, deadline, timestamps, process checkpoint or current-guide law.',
                     'Tool output exit_code text is a public execution observation, not an official success label.',
                     'No-positive task source q_plus remains undefined; unselected all trials are not failed.',
                     'Teacher persistent bash and native tmux retain different physical tool semantics.'])
    (OUT / 'availability_and_duplicates.json').write_text(json.dumps(report, indent=2) + '\n')
    protocol = dict(frozen_at=datetime.now(timezone.utc).isoformat(), stage='source_only_plan_not_authorized_to_encode_or_fit',
        motivation='Initial-head source validation failed; new hypothesis: causal first-action feedback provides observable state information.',
        public_feature_file=str(public_path), extraction_script=str(ROOT/'scripts/audit_tmax_first_action_feedback.py'),
        renderer_allowlist=['sections.instruction','sections.initial_head','sections.first_action_feedback'],
        render=dict(instruction='Exact original first public user instruction, only known leading harness prefix removed.',
                    initial_head='Exact public first assistant reasoning/content and actual named tool calls with original arguments.',
                    first_action_feedback='Every contiguous tool message immediately following that head, before next non-tool message, preserving full original content/order; association by exact original call ID.',
                    ids='Call IDs retained in provenance for audit, excluded from encoder; observed content never inferred or manufactured.',
                    no_feedback='Missing IDs/unfinished response must stay missing, not negative. Actual four no-call firstheads have immediate public harness Format error feedback; preserve it with explicit nonexecuted role, never synthesize bash execution. There are zero legal empty actions in this source.',
                    native='Future native renderer must capture actual post-execution terminal observations before next model response; bash is not renamed tmux or vice versa.'),
        encoder_proposal=dict(model='/cpfs01/models/Qwen/Qwen3-Embedding-4B', frozen=True,
                    instruction_cap=2048, initial_head_cap=3072, first_action_feedback_cap=3072,
                    cap_policy='Each segment token prefix; deterministic headers then wholeinput cap8192 including overhead; pre-encoding freeze actual header/cap implementation.',
                    pooling='last nonpadding token, L2-unit float32, left padding, no query prefix',
                    GPU='physical GPU1 only, original scorer stays live; no encoding until root review'),
        fixed_fit_proposal=dict(target='Per-task log(q_author_success_K1/p_all_K1), not current value or official success.',
                    source_priors=[.5,.5], full_reference_keeps_positive_overlap=True,
                    objective='Same fixed weighted source BCE +.01/2||theta||², unpenalized centered task nuisance and beta.',
                    boundary='Attempted-firsthead feedback state, including observed public format rejections; 6627 executed bash states and2 nonexecuted rejection states remain distinct, not falsely all K1-executed states.',
                    groups='Exact same original1136 public-task/instruction groups; unchanged909training/227sourcevalidation and original exclusions including next8.',
                    missing='No boundary reselection, task replacement or available-only weight renormalization; retain planned denominator and report extraction coverage before fit.',
                    optimizer='One L-BFGS-B call with same fixed maxiter2000/ftol1e-12/gtol1e-8; no hyperparameter search.',
                    source_validation='Taskmacro AUC separately all227 and original52 mixed/source-distinguishable task groups, allpositive controls remain included.',
                    chronology='A new exploratory hypothesis after seeing initial-head source validation; not an independent confirmation of that failed model.'),
        costs=dict(actor_calls=0, APIs=0, fits=0, encoder_calls=0, planned_unique_inputs=report['positive_defined']['unique_task_K1_inputs'],
                   anticipated_local_GPU_seconds='Reusing actual initialhead6492 unique385sec suggests comparable scale, longer3072 feedback may increase runtime; measure, do not invoice this estimate.'),
        exclusions_inherited=str(HEAD_OUT/'protocol.json'), service_unchanged=True,
        extraction_revision='Before any new encoding/fit, actual inspection corrected4 no-call heads from empty to public harness format-rejected; no commands repaired or executed.',
        source_fit_online_deployment_authorized=False)
    (OUT / 'prospective_K1_source_plan.json').write_text(json.dumps(protocol, indent=2) + '\n')
    print(json.dumps({k:report[k] for k in ['counters','first_action_tool_names','all','positive_defined','source_training','source_validation']}))


if __name__ == '__main__':
    main()
