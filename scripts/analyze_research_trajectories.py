"""Offline public-trajectory comparison; verifier labels never feed the actor."""
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from scripts.run_tb21_v79_sampling import ROOT
from scripts.analyze_v68_results import result_metadata

HISTORY=Path('/cpfs01/pnx/terminal-bench-2-1/jobs/tb-2-1-qwen-full2')
ERROR=re.compile(r'(?m)^(?:Traceback \(most recent call last\):|(?:\w+Error|Error):|E\s{3}|FAILED\s|ERROR\s|bash:.*(?:not found|No such file))')
TEST=re.compile(r'\b(?:pytest|unittest|ctest|cargo test|npm test|make test|EXPLAIN|perf_counter|timeit)\b', re.I)


def contract(config):
    a=config['agents'][0];k=a.get('kwargs',{})
    return dict(model=a.get('model_name'),actor=a.get('import_path') or a.get('name'),
        api_base=k.get('api_base'),temperature=k.get('temperature'),seed=k.get('sampling_seed'),
        agent_override_timeout=a.get('override_timeout_sec'),
        timeout_multiplier=config.get('timeout_multiplier',1),
        reply_cap=k.get('llm_kwargs',{}).get('max_tokens'),
        whole_returned_cap=k.get('total_token_limit'),sampling_budget_sec=k.get('sampling_budget_sec'),
        meaningful_action_limit=k.get('meaningful_action_limit'),
        experience_use_guide=k.get('experience_use_guide',True),
        sampling_mode=k.get('sampling_mode'))


def public_trace(path):
    document=json.loads(path.read_text());rows=[];last=None;repeat=0
    for step in document['steps']:
        if step['source']!='agent':continue
        commands=[call['arguments'].get('keystrokes','') for call in step.get('tool_calls',[])]
        meaningful=[c for c in commands if c.strip()]
        observation=step.get('observation') or {}
        output='\n'.join(r.get('content','') for r in observation.get('results',[]))
        identical=bool(meaningful and meaningful==last)
        repeat+=identical
        if meaningful:last=meaningful
        rows.append(dict(step_id=step['step_id'],commands=commands,
            meaningful_command_count=len(meaningful),poll=not meaningful,
            repeated_command_batch=identical,public_error_pattern=bool(ERROR.search(output)),
            mentions_test_or_performance_command=any(TEST.search(c) for c in commands),
            observation_tail=output[-700:]))
    return dict(path=str(path),retained_agent_turns=len(rows),
        meaningful_commands=sum(r['meaningful_command_count'] for r in rows),
        polls=sum(r['poll'] for r in rows),repeated_command_batches=repeat,
        error_pattern_turns=sum(r['public_error_pattern'] for r in rows),
        test_or_performance_mentions=sum(r['mentions_test_or_performance_command'] for r in rows),
        first_error_step=next((r['step_id'] for r in rows if r['public_error_pattern']),None),
        first_test_mention_step=next((r['step_id'] for r in rows if r['mentions_test_or_performance_command']),None),
        actions=rows,
        limitations='Retained public trace only. Pattern counts are descriptive, not correctness labels. '
          'Reconstructed timestamps are not execution timings. Rejected candidates and replay cost use sampler events separately.')


def main():
    manifests=[ROOT/'artifacts/research_value_mh_v1_launch_20261011.json',
               ROOT/'artifacts/research_action_boundary_v2_launch_20261011.json',
               ROOT/'artifacts/research_expanded_boundary_launch_20261011.json']
    entries=[];tasks=set()
    for manifest in manifests:
        if not manifest.exists():continue
        m=json.loads(manifest.read_text())
        for c in m['cells']:
            tasks.add(c['task'])
            # Compare complete retained trajectories, not partial logs mid-write.
            paths=list(Path(c['job']).glob('*/result.json'))
            if not paths:continue
            result=max((result_metadata(p) for p in paths),key=lambda r:r['finished_at'] or '')
            trajectory=Path(result['result']).parent/'agent/trajectory.json'
            if not trajectory.exists():continue
            entries.append(dict(task=c['task'],arm=c['arm'],host=c['host'],seed=c['seed'],
                experiment=manifest.stem,result=result,
                contract=contract(json.loads(Path(c['config']).read_text())),
                trace=public_trace(trajectory)))
    historical=[]
    inventory=ROOT/'artifacts/reusable_base_inventory_20261011.json'
    if inventory.exists():
        for reference in json.loads(inventory.read_text())['selected_references']:
            trajectory=Path(reference['public_trajectory'])
            if trajectory.exists():
                historical.append(dict(task=reference['task'],arm='historical_base',result=reference['result'],
                    contract=reference['contract'],trace=public_trace(trajectory)))
    else:
        base_config=contract(json.loads((HISTORY/'config.json').read_text()))
        for p in HISTORY.glob('*/result.json'):
            task=p.parent.name.split('__')[0]
            if task not in tasks:continue
            trajectory=p.parent/'agent/trajectory.json'
            if trajectory.exists():
                historical.append(dict(task=task,arm='historical_base',result=result_metadata(p),
                    contract=base_config,trace=public_trace(trajectory)))
    comparisons=[]
    for row in entries:
        for base in historical:
            if row['task']!=base['task'] or row['contract']['model']!=base['contract']['model']:continue
            left=row['trace']['actions'];right=base['trace']['actions']
            common=0
            for a,b in zip(left,right):
                if a['commands']!=b['commands']:break
                common+=1
            differences={k:dict(current=v,historical=base['contract'][k]) for k,v in row['contract'].items()
                         if v!=base['contract'][k]}
            comparisons.append(dict(task=row['task'],arm=row['arm'],
                current_reward=row['result']['reward'],historical_reward=base['result']['reward'],
                exactly_shared_command_batches=common,contract_differences=differences,
                eligible_for_matched_budget_outcome_claim=False,
                scope='Historical trajectory context; different budgets/actor/host/seed prevent a causal method comparison.'))
    out=dict(at=datetime.now(timezone.utc).isoformat(),offline_only=True,
        export_to_actor=False,completed_research=entries,historical_base=historical,
        historical_comparisons=comparisons,
        paired_formal_key=['model','host','task','seed'],
        interpretation='New matching base trials provide the outcome/cost comparison; historical traces provide diagnostic context.')
    target=ROOT/'artifacts/research_trajectory_comparison_20261011.json'
    target.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(report=str(target),research_traces=len(entries),historical_base_traces=len(historical),
        research=[dict(task=r['task'],arm=r['arm'],reward=r['result']['reward'],
            **{k:r['trace'][k] for k in ['retained_agent_turns','meaningful_commands','polls','repeated_command_batches','error_pattern_turns','test_or_performance_mentions']}) for r in entries])))


if __name__=='__main__':main()
