"""Evidence summary for the frozen historical selection and value experiments."""
from collections import defaultdict
from datetime import datetime,timezone
import json
import math
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT=Path('/cpfs01/pnx/power_agent')
BASE=ROOT/'artifacts/historical_selection_round108_20261015'


def validation_suite(direct):
    art=ROOT/'artifacts'
    def read(name):return json.loads((art/name).read_text())
    context=read('full_context_selection_round113_20261015/analysis.json')
    sampling=read('frozen_pool_sampling_round114_20261015/results.json')
    reasoned=read('reasoned_selection_comparison_round118_20261015.json')
    execution=read('executed_repair_evidence_round120_20261015.json')
    theory=read('test_time_RL_distribution_audit_round107_20261015.json')
    catalog=json.loads((ROOT/'data/reasoning_sampling_survey_20261015/annotated_catalog.json').read_text())
    experiments={name:{key:e[key] for key in ['source','summaries','costs','all_planned_responses_returned']}
                 for name,e in reasoned['experiments'].items()}
    costs=[e['costs'] for e in experiments.values()]
    completed_direct=[r for r in direct.values() if r.get('phase')=='complete']
    ledger=execution['inference_accounting']
    known_input=(sum(r['prompt_tokens'] for r in completed_direct)+context['actual_new_input_tokens']
                 +sum(c['input_tokens'] for c in costs)+ledger['known_prompt_tokens'])
    known_output=(sum(r['completion_tokens'] for r in completed_direct)+context['actual_new_output_tokens']
                  +sum(c['output_tokens'] for c in costs)+ledger['known_completion_tokens'])
    unknown=(sum(c['inflight_requests']+c['request_errors'] for c in costs)
             +ledger['requests_with_unknown_final_usage'])
    active=[]
    for directory in [BASE,art/'contract_priority_selection_round115_20261015']:
        for file in directory.glob('runner_*.json'):
            state=json.loads(file.read_text());pid=state['pid'];proc=Path(f'/proc/{pid}/stat')
            if proc.exists() and proc.read_text().rsplit(')',1)[1].split()[0]!='Z':
                active.append(dict(pid=pid,runner=str(file)))
    all_returned=all(e['all_planned_responses_returned'] for e in experiments.values())
    all_cleaned=all(t['cleanup_complete'] for t in execution['trials'])
    return dict(
        scope='Incremental validation of frozen historical candidates and public-state diagnostics; no fresh online policy gain claim.',
        reasoned_snapshot_at=reasoned['at'],execution_snapshot_at=execution['at'],
        expanded_context=context,
        conditional_sampling={k:v for k,v in sampling.items() if k!='predictions'},
        conditional_terminal_ranking=read('conditional_terminal_ranking_round122_20261015/analysis.json'),
        reasoned_comparators=experiments,
        execution_diagnostics=dict(source=str(art/'executed_repair_evidence_round120_20261015.json'),
            attempts=execution['trials'],inference_accounting=ledger,all_attempts_cleaned=all_cleaned),
        theoretical_counterexamples=dict(source=str(art/'test_time_RL_distribution_audit_round107_20261015.json'),
            scope=theory['scope'],model_calls=theory['model_calls'],
            local_tilt_vs_global_target_TV=theory['future_value']['local_TV'],
            correct_future_value_TV=theory['future_value']['corrected_TV'],
            one_MH_update_TV=theory['MH']['one_update_TV'],
            MH_invariant_TV=theory['MH']['invariant_TV']),
        literature=dict(entries=len(catalog['entries']),papers=len(catalog['entries'])-1,
            author_technical_articles=1,method_level_paper_reviews=sum(
                e['review_depth']=='原文方法、假设或附录定点核对' for e in catalog['entries']),
            source=str(ROOT/'data/reasoning_sampling_survey_20261015/annotated_catalog.json')),
        audits=dict(auxiliary_value=read('completed_value_audit_round121_20261015.json'),
                    frozen_candidates=read('historical_candidate_snapshot_audit_round123_20261015.json'),
                    runtime_snapshot=read('trajectory_validation_runtime_round121_20261015.json')),
        coverage_limits=read('frozen_pair_validation_limits_round121_20261015.json'),
        incremental_costs=dict(known_input_tokens=known_input,known_output_tokens=known_output,
            requests_with_unknown_final_usage=unknown,
            scope='Token lower bounds; cached command replay is not counted twice. Reported input counts include KV-cached tokens. Excludes pre-existing candidate generation and CPU-only analysis. Not GPU-seconds or FLOPs.'),
        status=dict(all_reasoned_responses_returned=all_returned,all_diagnostics_cleaned=all_cleaned,
            active_comparison_controllers=active,ready_for_completion_audit=all_returned and all_cleaned and not active,
            complete_cost_accounting=unknown==0),
        limitations=[
            'Posthoc method development on known historical outcomes; no untouched confirmation claim.',
            'Historical policies are heterogeneous, not IID samples from one Gibbs target.',
            'Outcome-identifiable bounds do not fabricate pending choices or costs.',
            'Three interrupted diagnostic requests have unknown final usage, retained as lower bounds.',
            'A public probe or single continuation is not whole-task reward or expected action value.',
            'Initial point scores used a 72k trace cap; expanded-context scores are separately reported.',
            'Absence of statistical significance is not equivalence or proof of universal ineffectiveness.'])


def paired_summary(selected,base):
    selected,base=np.asarray(selected,dtype=float),np.asarray(base,dtype=float)
    gain=selected-base;n=len(gain)
    wins=int(np.sum(gain>0));losses=int(np.sum(gain<0));k=wins+losses
    p=min(1.,2*sum(math.comb(k,i) for i in range(min(wins,losses)+1))/2**k) if k else 1.
    rng=np.random.RandomState(202610112)
    bootstrap=[float(gain[rng.randint(n,size=n)].mean()) for _ in range(3000)] if n else []
    return dict(tasks=n,selected_successes=float(selected.sum()),base_successes=float(base.sum()),
                wins=wins,losses=losses,paired_gain_count=float(gain.sum()),
                paired_gain_fraction=float(gain.mean()) if n else None,
                task_bootstrap_gain_95_interval=np.percentile(bootstrap,[2.5,97.5]).tolist() if n else None,
                exact_McNemar_two_sided_p=p,interval_scope='Exploratory task bootstrap; no multiple-comparison adjustment.')


def main():
    analysis=json.loads((BASE/'analysis.json').read_text())
    labels={r['candidate_id']:r for r in json.loads((BASE/'analysis_labels.json').read_text())['records']}
    public=json.loads((BASE/'public_index.json').read_text())['candidates']
    direct={p.stem:json.loads(p.read_text()) for p in (BASE/'scores/point_direct').glob('*.json')}
    points={k:r['score'] for k,r in direct.items() if r.get('phase')=='complete'}
    result=dict(at=datetime.now(timezone.utc).isoformat(),point_completed=len(points),
                expected_public_candidates=len(public),truncated_public_records=sum(c['trace_truncated'] for c in public),
                first_seed_primary={},reused_second_seed_secondary={},pool_analysis={},
                limitations=['Retrospective historical data; not a fresh online policy comparison.',
                             'Old second-seed data are reused without starting new seed runs.',
                             'Score AUC is across states, not causal action value.',
                             'The last delivery_check regex-chess run overlapped the new prefill sweep; its timing is confounded.',
                             'Cost-incomplete trials remain scored, with cost lower bounds explicitly retained.'])
    for cohort,key in [('r90','first_seed_primary'),('r95','reused_second_seed_secondary')]:
        rows=[r for r in analysis['pairs'] if r['cohort']==cohort and 'point_direct' in r['selections']]
        for split in ['all','development16','confirmation_other_tasks']:
            group=[r for r in rows if split=='all' or r['split']==split]
            if group:result[key][split]=paired_summary([r['selections']['point_direct']['reward'] for r in group],
                                                      [r['base_reward'] for r in group])
    all_ids=sorted(points)
    result['direct_across_trajectory_AUC']=float(roc_auc_score([labels[k]['reward'] for k in all_ids],
                                                             [points[k] for k in all_ids]))
    pools=defaultdict(dict)
    for k,r in labels.items():pools[r['task']][r['cohort']+'_'+r['arm']]=k
    for name,required in [
        ('four_existing_trajectories',['r90_base80k','r90_full_semantic80k','r95_base80k','r95_full_semantic80k']),
        ('five_development_methods',['r90_base80k','r90_full_semantic80k','r106_experience_prompt','r106_task_best2','r106_delivery_check'])]:
        rows=[]
        for task,pool in pools.items():
            if not all(k in pool and pool[k] in points for k in required):continue
            ids=[pool[k] for k in required]
            # Stable reference-first ties: this is a disclosed selection policy.
            chosen=max(ids,key=lambda k:points[k])
            rows.append(dict(task=task,base=labels[ids[0]]['reward'],selected=labels[chosen]['reward'],
                             oracle=max(labels[k]['reward'] for k in ids),candidate_count=len(ids),
                             random_expected=float(np.mean([labels[k]['reward'] for k in ids]))))
        result['pool_analysis'][name]=dict(paired=paired_summary([r['selected'] for r in rows],[r['base'] for r in rows]),
            oracle_successes=sum(r['oracle'] for r in rows),random_expected=sum(r['random_expected'] for r in rows),
            tasks=[r['task'] for r in rows],scope='Different historical policies, not IID sampling or matched fresh cost.')
    transfer=json.loads((ROOT/'artifacts/cross_model_terminal_value_round110_20261015/results.json').read_text())
    result['cross_model_learned_score']={v:{c:{k:x for k,x in d.items() if k!='pair_selections'}
                                         for c,d in transfer[v].items()}
                                         for v in ['instruction_only','instruction_and_execution']}
    result['public_recovery_value']=json.loads((ROOT/'artifacts/public_recovery_value_round109_20261015/results.json').read_text())
    result['pair_reasoning_progress']=analysis['selection_summaries']
    result['judge_costs_so_far']=analysis['judge_physical_cost']
    result['initial_point_context_cap']=72000
    result['judge_costs_so_far_scope']='Original-runner legacy count only; use validation_suite.incremental_costs for the combined validation ledger.'
    result['validation_suite']=validation_suite(direct)
    continuation=ROOT/'artifacts/independent_contract_summary_round125_20261015.json'
    if continuation.exists():
        result['continuation_experiments']=dict(
            scope='Work after the round124 completion audit; costs are separate from validation_suite.incremental_costs.',
            independent_task_contract_pilot=dict(source=str(continuation),summary=json.loads(continuation.read_text())))
    execution_pilot=ROOT/'artifacts/tb21_analysis_qwen35_execution_branch_round126_20261015.json'
    if execution_pilot.exists():
        result.setdefault('continuation_experiments',{})['executed_branch_sampling_pilot']=dict(
            source=str(execution_pilot),summary=json.loads(execution_pilot.read_text()),
            completion_audit=str(ROOT/'artifacts/execution_sampling_completion_round126_20261015.json'),
            scope='Three inspected development tasks, four online methods; separate costs, no generalization claim.')
    process_study=ROOT/'artifacts/prefix_value_study_round128_20261016.json'
    if process_study.exists():
        study=json.loads(process_study.read_text())
        result.setdefault('continuation_experiments',{})['single_path_process_value_study']=dict(
            source=str(process_study),scope='89 tasks / three fresh arms, Qwen3.5 on local and remote147; separate costs, see source for live status.',
            planned_trials=study['planned_trials'],terminal_trials=study['terminal_trials'],
            valid_scored_trials=study.get('valid_scored_trials'),
            live_report=str(ROOT/'reports/prefix_value_validation_round128_20261016.md'),
            remote_recovery_state=str(ROOT/'artifacts/remote147_recovery_round132_20261016.json'),
            outcomes_complete=study.get('outcomes_complete',False),complete_cost_accounting=study.get('complete_cost_accounting',False),
            summaries=study['summaries'],costs=study['costs'],
            interface_diagnostics=str(ROOT/'artifacts/prefix_value_interface_costs_round127_20261016.json'))
    mathematical_progress=ROOT/'artifacts/mathematical_sampling_progress_round146_20261016.json'
    if mathematical_progress.exists():
        result.setdefault('continuation_experiments',{})['mathematical_generation_sampling']=dict(
            source=str(mathematical_progress),summary=json.loads(mathematical_progress.read_text()),
            scope='New conditional math and local in-generation validation; separate from closed round124 cost ledger. Goal remains active, no new efficacy claim.')
    result['completed_conclusions']=[
        'Direct public-trace scoring is not enough: first-seed selection equals base overall and is lower on the non-development task subset.',
        'A learned cross-model score improves across-task AUC but does not consistently improve within-task selection.',
        'The small recovery-value model adds little action-specific information beyond past state on the larger grouped cross-validation.',
        'Within-task linear pairwise ranking does not resolve selection: 22/85 versus base25 and 21/69 versus base20; conclusions are limited to these features and transfer data.',
        'All public-state diagnostic attempts ended and cleaned up; SQLite has three official failures despite passing public format checks.',
        'Full forward/reverse comparison and its cost completeness are tracked separately in validation_suite.status; no online gain claimed.']
    path=ROOT/'artifacts/historical_validation_evidence_round112_20261015.json'
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(at=result['at'],point_completed=result['point_completed'],
        suite_status=result['validation_suite']['status'],
        incremental_costs=result['validation_suite']['incremental_costs']),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
