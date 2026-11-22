"""Offline cohorts for original-policy action-value validation using old bases.

No labels are sent to an actor or used to choose a live hyperparameter. Exact
retained native token prefixes and text-only prefixes are reported separately.
No hash identifiers: comparisons use literal serialized profiles and tokens.
"""
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from tokenizers import Tokenizer

from scripts.analyze_v68_results import result_metadata
from scripts.audit_research_selection import verifier_audit

ROOT=Path('/cpfs01/pnx/power_agent')
OUTPUT=ROOT/'artifacts/existing_base_prefix_cohorts_20261011.json'


def profile(config):
    actor=json.loads(json.dumps(config['agents'][0]))
    actor.pop('concurrency_group',None);actor.pop('n_concurrent',None)
    kwargs=actor.get('kwargs',{})
    for key in ['sampling_seed','record_terminal_session','collect_rollout_details']:
        kwargs.pop(key,None)
    return dict(actor=actor,timeout_multiplier=config.get('timeout_multiplier',1),
        environment_import=config['environment'].get('import_path'))


def cohorts(rows,anchored):
    groups=defaultdict(list)
    for row in rows:
        key=[row['task'],row['profile'],row['prefix_kind'],row['initial_prefix']]
        if anchored:key.append(row['reasoning_prefix'])
        groups[json.dumps(key,sort_keys=True)].append(row)
    out=[]
    for group in groups.values():
        if len(group)<2:continue
        out.append(dict(task=group[0]['task'],model=group[0]['model'],
            profile=group[0]['profile'],prefix_kind=group[0]['prefix_kind'],
            initial_prefix=group[0]['initial_prefix'],
            reasoning_prefix=group[0]['reasoning_prefix'] if anchored else None,
            trials=len(group),distinct_actions=len({json.dumps(r['commands'],sort_keys=True) for r in group}),
            successes=sum(r['reward']==1 for r in group),
            record_indices=[r['record_index'] for r in group]))
    return sorted(out,key=lambda g:(g['model'],g['task'],g['record_indices']))


def main():
    inventory=json.loads((ROOT/'artifacts/reusable_base_inventory_20261011.json').read_text())
    rows=[];excluded=Counter();tokenizers={}
    for entry in sorted(inventory['configs'],key=lambda r:r['config']):
        config_path=Path(entry['config']);config=json.loads(config_path.read_text())
        actor=config['agents'][0];model=actor['model_name'];kw=actor.get('kwargs',{})
        for path in sorted(config_path.parent.glob('*/result.json')):
            result=result_metadata(path)
            if result['exception'] is not None or result['reward'] is None:
                excluded['unscored_or_exception']+=1;continue
            task=result['task'];task_dir=Path('/cpfs01/pnx/terminal-bench-2-1/tasks')/task
            if not task_dir.exists():excluded['not_current_tb_task']+=1;continue
            audit=verifier_audit(result)
            if audit['status']!='no_detected_infrastructure_error':
                excluded[audit['status']]+=1;continue
            trajectory=path.parent/'agent/trajectory.json'
            if not trajectory.exists():excluded['missing_trajectory']+=1;continue
            document=json.loads(trajectory.read_text())
            initial=next((s for s in document['steps'] if s['source']=='user'),None)
            first=next((s for s in document['steps'] if s['source']=='agent'),None)
            if not initial or not first:excluded['missing_initial_steps']+=1;continue
            calls=first.get('tool_calls') or []
            commands=[dict(keystrokes=c['arguments'].get('keystrokes',''),
                duration=c['arguments'].get('duration',.1)) for c in calls]
            if not any(c['keystrokes'].strip() for c in commands):
                excluded['first_action_poll_or_no_command']+=1;continue
            metrics=first.get('metrics') or {};ids=metrics.get('completion_token_ids') or []
            native=metrics.get('prompt_token_ids')
            output_count=len(ids) if ids else metrics.get('completion_tokens')
            cap=kw.get('llm_kwargs',{}).get('max_tokens')
            if output_count and (output_count>8192 or cap and output_count>=cap):
                excluded['outside_short_complete_response_domain']+=1;continue
            if native is not None and ids:
                if model not in tokenizers:
                    directory=kw.get('llm_kwargs',{}).get('tokenizer_path')
                    if not directory:
                        family=model.removeprefix('openai/').split('/')[-1]
                        directory=next(str(p) for p in [Path('/cpfs01/pnx/models/Qwen')/family,Path('/cpfs01/models/Qwen')/family] if (p/'tokenizer.json').exists())
                    p=Path(directory);tokenizers[model]=Tokenizer.from_file(str(p if p.is_file() else p/'tokenizer.json'))
                close=tokenizers[model].encode('</think>',add_special_tokens=False).ids
                assert len(close)==1
                anchor=ids.index(close[0])+1 if close[0] in ids else 0
                prefix=native;reasoning=ids[:anchor];kind='native_token_ids'
            else:
                prefix=initial['message'];reasoning=first.get('reasoning_content') or ''
                kind='retained_text_only'
            rows.append(dict(record_index=len(rows),task=task,model=model,
                profile=profile(config),prefix_kind=kind,initial_prefix=prefix,
                reasoning_prefix=reasoning,initial_public_message=initial['message'],
                commands=commands,first_response_tokens=output_count,
                reward=result['reward'],trajectory=str(trajectory),result=str(path),
                config=str(config_path),result_usage={k:result[k] for k in ['n_input_tokens','n_cache_tokens','n_output_tokens']}))
    full=cohorts(rows,False);anchored=cohorts(rows,True)
    out=dict(at=datetime.now(timezone.utc).isoformat(),offline_only=True,
        labels_exported_online=False,parameters_fit=False,rows=rows,
        first_prefix_cohorts=full,reasoning_anchored_cohorts=anchored,
        excluded=dict(excluded),profiles_scanned=len(inventory['configs']),
        summary=dict(records=len(rows),distinct_tasks=len({r['task'] for r in rows}),
            native_records=sum(r['prefix_kind']=='native_token_ids' for r in rows),
            initial_prefix_cohorts=len(full),reasoning_anchored_cohorts=len(anchored),
            initial_prefix_distinct_action_cohorts=sum(g['distinct_actions']>1 for g in full),
            anchored_distinct_action_cohorts=sum(g['distinct_actions']>1 for g in anchored),
            initial_prefix_mixed_outcome_cohorts=sum(0<g['successes']<g['trials'] for g in full)),
        limitations='Same recorded actor/profile and exact retained tokens are necessary but do not prove '
            'stable historical weights, identical hidden environment state, or iid continuation samples. '
            'Text-only matches cannot certify native token equality. Outcomes use each historical budget. '
            'An initial-prefix cohort with different reasoning cannot validate the deployed anchored kernel. '
            'Every cohort with at least two records is retained regardless of its success labels.')
    OUTPUT.write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(dict(report=str(OUTPUT),**out['summary'],excluded=out['excluded'])))


if __name__=='__main__':main()
