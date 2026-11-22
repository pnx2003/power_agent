"""Read-only within-model/task/seed comparisons for the expanded pilot."""
import json
from collections import Counter
from datetime import datetime, timezone

from scripts.run_research_expanded_boundary import MANIFEST, MARKER
from scripts.run_research_action_boundary_mh import collect
from scripts.run_tb21_v79_sampling import ROOT, alive
from scripts.check_research_action_boundary_mh import events
from scripts.audit_research_selection import verifier_audit


def historical_reference_comparison(m):
    from pathlib import Path
    from scripts.analyze_v68_results import result_metadata
    refs={}; metadata={}; records=[]
    key=lambda c:(c['host'],c['task'],c['seed'])
    cells={key(c):c for c in m['cells'] if c['status']=='reused_existing_base'
           and c.get('reused_baseline_result')}
    for c in m['cells']:
        r=c.get('result'); reference=cells.get(key(c))
        if c['arm'] in ('guide','base') or not reference or not r or r['exception'] or r['reward'] is None:continue
        path=reference['reused_baseline_result']
        if path not in refs:
            refs[path]=result_metadata(Path(path))
            cfg=json.loads(Path(reference['reused_baseline_config']).read_text())
            actor=cfg['agents'][0];kw=actor.get('kwargs',{})
            metadata[path]=dict(model=actor['model_name'],actor_import=actor.get('import_path'),
                temperature=kw.get('temperature'),reply_cap=kw.get('llm_kwargs',{}).get('max_tokens'),
                total_returned_cap=kw.get('total_token_limit'),timeout_override=actor.get('override_timeout_sec'),
                timeout_multiplier=cfg.get('timeout_multiplier',1.))
        b=refs[path]
        if b['exception'] or b['reward'] is None:continue
        if metadata[path]['model']!=c['model_name']:continue
        elapsed=None;execution=b.get('agent_execution') or {}
        if execution.get('started_at') and execution.get('finished_at'):
            elapsed=(datetime.fromisoformat(execution['finished_at'].replace('Z','+00:00'))-
                     datetime.fromisoformat(execution['started_at'].replace('Z','+00:00'))).total_seconds()
        clean=verifier_audit(r)['status']=='no_detected_infrastructure_error' and verifier_audit(b)['status']=='no_detected_infrastructure_error'
        cutoff=None if elapsed is None else int(b['reward']==1 and elapsed<=c['agent_timeout_sec'] and b['n_output_tokens']<=131072)
        records.append(dict(model=c['model_name'],arm=c['arm'],task=c['task'],host=c['host'],seed=c['seed'],
            method_result=r['result'],method_reward=r['reward'],method_output_tokens=r['n_output_tokens'],
            historical_result=path,historical_reward=b['reward'],historical_output_tokens=b['n_output_tokens'],
            historical_agent_seconds=elapsed,current_official_agent_seconds=c['agent_timeout_sec'],
            historical_final_pass_meets_current_time_and_total_output_cutoff=cutoff,
            historical_profile=metadata[path],verifier_screened=clean,strict_matched_control=False))
    summary={}
    for model in sorted({r['model'] for r in records}):
        summary[model]={}
        for arm in sorted({r['arm'] for r in records if r['model']==model}):
            rows=[r for r in records if r['model']==model and r['arm']==arm and r['verifier_screened']]
            tasks={}
            for r in rows:tasks.setdefault(r['task'],[]).append(r)
            averaged=[]
            for task,group in tasks.items():
                baselines={r['historical_result']:r for r in group}
                if len(baselines)!=1:continue
                b=next(iter(baselines.values()))
                averaged.append(dict(task=task,method_trials=len(group),
                    method_mean_pass=sum(r['method_reward'] for r in group)/len(group),
                    method_mean_output=sum(r['method_output_tokens'] for r in group)/len(group),
                    historical_pass=b['historical_reward'],historical_output=b['historical_output_tokens'],
                    historical_cutoff_pass=b['historical_final_pass_meets_current_time_and_total_output_cutoff']))
            denominator=sum(r['historical_output'] for r in averaged)
            summary[model][arm]=dict(method_trial_comparisons=len(rows),distinct_tasks=len(averaged),
                unique_historical_results=len({r['historical_result'] for r in rows}),
                sum_task_mean_method_passes=sum(r['method_mean_pass'] for r in averaged),
                historical_passes=sum(r['historical_pass'] for r in averaged),
                historical_cutoff_passes=sum(r['historical_cutoff_pass'] for r in averaged if r['historical_cutoff_pass'] is not None),
                historical_cutoff_unknown_tasks=sum(r['historical_cutoff_pass'] is None for r in averaged),
                task_averaged_output_ratio=sum(r['method_mean_output'] for r in averaged)/denominator if denominator else None,
                tasks=averaged)
    return dict(records=records,summary=summary,
        interpretation='Descriptive historical reference only: host/seed/source/actual budgets may differ. '
        'Repeated references are not independent baseline trials and are not charged as new attempts. '
        'Macro comparisons average method trials within each task before comparing its one selected historical result. '
        'Cutoff is a retrospective final-result time/output rule, not replaying or verifying the state at the earlier deadline; single-reply caps are reported, not reconstructed.')


def main():
    m=collect(json.loads(MANIFEST.read_text()))
    live_sampling={c['job']:events(c['job']) for c in m['cells'] if alive(c.get('pid'))}
    def phase(cell):
        sampling=live_sampling[cell['job']]
        counts=sampling['counts']
        if cell.get('result'):return 'final_cleanup'
        if counts.get('practical_experience_mh_summary'):return 'verifier_or_artifact_collection'
        if counts.get('root_snapshot'):return 'agent_execution'
        if counts.get('training_experience_target_frozen'):return 'initial_snapshot_preparation'
        return 'environment_preparation'
    def scored(c):
        r=c.get('result')
        return bool(r and r['exception'] is None and r['reward'] is not None)
    def usage(cells):
        return {k:sum(c['result'][k] for c in cells) for k in
                ('n_input_tokens','n_cache_tokens','n_output_tokens')}
    def attempt_accounting(cells):
        current=[c for c in cells if c.get('result')]
        archived=[a for c in cells for a in c.get('previous_infrastructure_attempts',[])]
        transport=[a for c in cells for a in c.get('previous_transport_attempts',[])]
        transport_results=[]
        from scripts.analyze_v68_results import result_metadata
        for attempt in transport:
            paths=list((ROOT/attempt['job']).glob('*/result.json'))
            if paths:
                transport_results.append(dict(result=max((result_metadata(p) for p in paths),key=lambda r:r['finished_at'] or '')))
        return dict(current_completed_usage=usage(current),
            archived_infrastructure_attempts=len(archived),
            archived_infrastructure_usage=usage(archived),
            archived_transport_attempts=len(transport),
            archived_transport_completed_usage=usage(transport_results),
            archived_transport_usage_unknown=len(transport)-len(transport_results),
            all_completed_attempts_usage=usage(current+archived+transport_results),
            accounting_scope='Completed attempts only; ongoing usage is not yet included. '
                'Paired score/cost comparisons use current scored attempts; archived '
                'infrastructure costs remain explicitly reported here.')
    integrity={c['job']:verifier_audit(c['result'])['status'] for c in m['cells'] if scored(c)}
    def screened_comparison(rows,method_arm,control_arm):
        key=lambda c:(c['host'],c['task'],c['seed'])
        controls={key(c):c for c in rows if c['arm']==control_arm and scored(c)}
        common=[c for c in rows if c['arm']==method_arm and scored(c) and key(c) in controls]
        verifier_screened=[c for c in common if integrity[c['job']]=='no_detected_infrastructure_error'
            and integrity[controls[key(c)]['job']]=='no_detected_infrastructure_error']
        protocol=lambda c:c.get('transport_revision','original_frozen_transport')
        screened=[c for c in verifier_screened if not control_arm.endswith('_neutral')
            or protocol(c)==protocol(controls[key(c)])]
        control=[controls[key(c)] for c in screened];a=usage(screened);b=usage(control)
        def seconds(chosen):
            values=[]
            for cell in chosen:
                execution=cell['result'].get('agent_execution') or {}
                if execution.get('started_at') and execution.get('finished_at'):
                    values.append((datetime.fromisoformat(execution['finished_at'].replace('Z','+00:00'))-
                        datetime.fromisoformat(execution['started_at'].replace('Z','+00:00'))).total_seconds())
            return dict(observed=len(values),total=sum(values))
        method_time=seconds(screened);control_time=seconds(control)
        au=a['n_input_tokens']-a['n_cache_tokens'];bu=b['n_input_tokens']-b['n_cache_tokens']
        return dict(raw_common_scored=len(common),screened_common_scored=len(screened),
            excluded_pairs=len(common)-len(screened),distinct_tasks=sorted({c['task'] for c in screened}),
            verifier_excluded_pairs=len(common)-len(verifier_screened),
            transport_protocol_excluded_pairs=len(verifier_screened)-len(screened),
            method_passed=sum(c['result']['reward']==1 for c in screened),
            control_passed=sum(c['result']['reward']==1 for c in control),
            method_usage=a,control_usage=b,
            output_ratio=a['n_output_tokens']/b['n_output_tokens'] if b['n_output_tokens'] else None,
            uncached_input_ratio=au/bu if bu else None,
            cache_token_ratio=a['n_cache_tokens']/b['n_cache_tokens'] if b['n_cache_tokens'] else None,
            input_cache_accounting_note=('RRM OpenAI responses currently omit cached-token counts; their zero cache placeholder makes the uncached input figure an upper bound for those calls. Raw combined tokens use different model tokenizers and are not dollars.'
                if method_arm=='public_rrm_feedback' else
                'Task compiler OpenAI responses currently omit cached-token counts. Their zero cache placeholder makes compiler uncached input an upper bound; compiler and actor use the same recorded model. Tokens are not dollars.'
                if method_arm=='task_precommit' else 'Native input/cache accounting for the recorded model.'),
            method_agent_time=method_time,control_agent_time=control_time,
            agent_time_ratio=method_time['total']/control_time['total'] if control_time['total'] and
                method_time['observed']==control_time['observed']==len(screened) else None,
            scope='No detected verifier infrastructure error in either arm. Neutral comparisons '
                'also require the same recorded transport revision. Raw rewards '
                'and exclusions remain reported; this is not the full planned-trial success rate.')
    summary={}; paired={}; reference_paired={}; component_paired={}
    for model in sorted({c['model_name'] for c in m['cells'] if c['model_name']}):
        rows=[c for c in m['cells'] if c['model_name']==model]
        summary[model]={}
        for arm in m['arms']:
            chosen=[c for c in rows if c['arm']==arm]
            done=[c for c in chosen if scored(c)]
            summary[model][arm]=dict(total=sum(c['status']!='reused_existing_base' for c in chosen),
                reused_reference_slots=sum(c['status']=='reused_existing_base' for c in chosen),scored=len(done),
                passed=sum(c['result']['reward']==1 for c in done),
                running=sum(alive(c.get('pid')) for c in chosen),
                errors=sum(bool(c.get('result') and c['result']['exception']) for c in chosen),
                attempts=attempt_accounting(chosen))
        key=lambda c:(c['host'],c['task'],c['seed'])
        paired[model]={}
        for arm in ('boundary_neutral','guide','base'):
            controls={key(c):c for c in rows if c['arm']==arm and scored(c)}
            common=[c for c in rows if c['arm']=='boundary_value' and scored(c) and key(c) in controls]
            control=[controls[key(c)] for c in common]
            a=usage(common);b=usage(control)
            paired[model][arm]=dict(common_scored=len(common),
                distinct_tasks=sorted({c['task'] for c in common}),
                method_passed=sum(c['result']['reward']==1 for c in common),
                control_passed=sum(c['result']['reward']==1 for c in control),
                method_usage=a,control_usage=b,
                output_ratio=a['n_output_tokens']/b['n_output_tokens'] if b['n_output_tokens'] else None,
                gains=[key(c) for c in common if c['result']['reward']==1 and controls[key(c)]['result']['reward']==0],
                losses=[key(c) for c in common if c['result']['reward']==0 and controls[key(c)]['result']['reward']==1])
        reference_paired[model]={}
        for arm in ('reference_neutral','guide','base'):
            controls={key(c):c for c in rows if c['arm']==arm and scored(c)}
            common=[c for c in rows if c['arm']=='reference_value' and scored(c) and key(c) in controls]
            control=[controls[key(c)] for c in common];a=usage(common);b=usage(control)
            reference_paired[model][arm]=dict(common_scored=len(common),
                distinct_tasks=sorted({c['task'] for c in common}),
                method_passed=sum(c['result']['reward']==1 for c in common),
                control_passed=sum(c['result']['reward']==1 for c in control),
                method_usage=a,control_usage=b,
                output_ratio=a['n_output_tokens']/b['n_output_tokens'] if b['n_output_tokens'] else None,
                gains=[key(c) for c in common if c['result']['reward']==1 and controls[key(c)]['result']['reward']==0],
                losses=[key(c) for c in common if c['result']['reward']==0 and controls[key(c)]['result']['reward']==1])
        component_paired[model]={}
        for arm in ('component_neutral','guide','base','boundary_value'):
            controls={key(c):c for c in rows if c['arm']==arm and scored(c)}
            common=[c for c in rows if c['arm']=='component_value' and scored(c) and key(c) in controls]
            control=[controls[key(c)] for c in common];a=usage(common);b=usage(control)
            component_paired[model][arm]=dict(common_scored=len(common),
                distinct_tasks=sorted({c['task'] for c in common}),
                method_passed=sum(c['result']['reward']==1 for c in common),
                control_passed=sum(c['result']['reward']==1 for c in control),
                method_usage=a,control_usage=b,
                output_ratio=a['n_output_tokens']/b['n_output_tokens'] if b['n_output_tokens'] else None,
                gains=[key(c) for c in common if c['result']['reward']==1 and controls[key(c)]['result']['reward']==0],
                losses=[key(c) for c in common if c['result']['reward']==0 and controls[key(c)]['result']['reward']==1])
    out=dict(at=datetime.now(timezone.utc).isoformat(),
        scheduler_alive=alive(m.get('scheduler_pid'),MARKER),total_trials=m['total_trials'],
        actual_trial_cells=sum(c['status']!='reused_existing_base' for c in m['cells']),
        linked_original_queue_cells=sum(bool(c.get('linked_manifest')) for c in m['cells']),
        attempts=attempt_accounting(m['cells']),
        status_counts=dict(Counter(c['status'] for c in m['cells'])),
        concurrency_by_host=m.get('concurrency_by_host',{}),
        concurrency_change_history=m.get('concurrency_change_history',[]),
        hosts=m['hosts'],summary=summary,paired=paired,reference_paired=reference_paired,
        component_paired=component_paired,
        descriptive_historical_base=historical_reference_comparison(m),
        broader_eight_task_paired={model:screened_comparison(
            [c for c in m['cells'] if c['model_name']==model and c.get('evaluation_cohort')=='broader_eight_task_comparison'],
            'pair_value','guide') for model in summary},
        broader_guided_pairwise={model:screened_comparison(
            [c for c in m['cells'] if c['model_name']==model and c.get('evaluation_cohort')=='broader_eight_task_comparison'],
            'guided_pair_value','guide') for model in summary},
        broader_hard_guided_pairwise={model:screened_comparison(
            [c for c in m['cells'] if c['model_name']==model and c.get('evaluation_cohort')=='broader_eight_task_comparison'],
            'guided_pair_hard','guide') for model in summary},
        integrity_screened_paired={model:{method:{arm:screened_comparison(
            [c for c in m['cells'] if c['model_name']==model],method,arm) for arm in controls}
            for method,controls in [('boundary_value',['boundary_neutral','guide','base']),
                ('reference_value',['reference_neutral','guide','base']),
                ('component_value',['component_neutral','guide','base']),
                ('delayed_value',['delayed_neutral','guide','base']),
                ('context_value',['context_neutral','delayed_value','guide','base']),
                ('soft_value',['context_value','guide','base']),
                ('late_soft_value',['soft_value','context_value','guide','base']),
                ('pair_value',['pair_neutral','context_value','guide','base']),
                ('late_pair_value',['pair_value','guide','base']),
                ('guided_pair_value',['guided_pair_neutral','pair_value','late_pair_value','guide','base']),
                ('guided_pair_hard',['guided_pair_value','guided_pair_neutral','guide','base']),
                ('anchored_guided_hard',['guided_pair_hard','guided_pair_value','guide','base']),
                ('completion_guided_hard',['guided_pair_hard','anchored_guided_hard','guide','base']),
                ('original_completion_hard',['original_no_search','completion_guided_hard','guide','base']),
                ('reasoned_original_hard',['original_completion_hard','original_no_search','completion_guided_hard','guide','base']),
                ('reasoned_guided_hard',['completion_guided_hard','reasoned_original_hard','guide','original_no_search','base']),
                ('bounded_thought_guided_hard',['reasoned_guided_hard','completion_guided_hard','guide','original_no_search','base']),
                ('public_rrm_feedback',['guide','original_no_search','base']),
                ('task_precommit',['guide','public_rrm_feedback','base'])]}
            for model in summary},
        active=[dict({k:c[k] for k in ('host','task','arm','seed','pid','model_name')},
            phase=phase(c),sampling=live_sampling[c['job']]) for c in m['cells'] if alive(c.get('pid'))],
        interpretation=m['interpretation'])
    (ROOT/'artifacts/research_expanded_boundary_progress_20261011.json').write_text(json.dumps(out,indent=2)+'\n')
    compact=dict(out);compact['hosts']={h:{k:v for k,v in row.items() if k not in ('preflight','last_error') or row['status']!='ready'} for h,row in m['hosts'].items()}
    print(json.dumps(compact))


if __name__=='__main__':main()
