"""Local-only paired outcomes and realized value interventions."""
import json
from pathlib import Path

ROOT=Path('/cpfs01/pnx/power_agent');ART=ROOT/'artifacts'

def first_response_comparison(left,right):
    traces=[]
    for row in [left,right]:
        path=Path(row['outcome']).parent/'agent/cumulative_mcmc_events.jsonl'
        events=[json.loads(line) for line in path.read_text().splitlines()]
        traces.append((next(e for e in events if e.get('event')=='root_snapshot'),
                       next(e for e in events if e.get('event')=='sample')))
    a,b=[t[1]['completion_token_ids'] for t in traces]
    first=next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))
    return dict(first_different_token_offset=first,
        difference_before_first_256_token_intervention=first<256,
        same_recorded_generation_seed=traces[0][1]['seed']==traces[1][1]['seed'],
        identical_initial_prompt=traces[0][0]['root_prompt']==traces[1][0]['root_prompt'],
        limitation='Independent executions; terminal hostnames may differ. Same seed does not imply an identical state or a replayed trajectory.')

def analyze(study):
    rows=[r for r in study['records'] if '127.0.0.1' in r['endpoint']]
    valid=[r for r in rows if r['official_valid']]
    method=[r for r in valid if r['arm']=='process_value']
    comparisons={}
    for left,right in [('process_value','process_zero'),('process_value','native_base')]:
        discordant=[]
        for task in sorted({r['task'] for r in valid}):
            by={r['arm']:r for r in valid if r['task']==task}
            if left in by and right in by and by[left]['reward']!=by[right]['reward']:
                discordant.append(dict(task=task,left_reward=by[left]['reward'],right_reward=by[right]['reward'],
                    method_guidance_sites=by[left]['steps'],method_changed_draws=by[left]['changed_token_choices'],
                    first_response=first_response_comparison(by[left],by[right]),
                    outcomes={arm:by[arm]['outcome'] for arm in [left,right]}))
        comparisons[left+'_vs_'+right]=dict(**study['summaries']['local']['comparisons'][left+'_vs_'+right],discordant_tasks=discordant)
    common=[]
    for task in sorted({r['task'] for r in valid}):
        by={r['arm']:r for r in valid if r['task']==task}
        if len(by)==3:common.append(task)
    common_arms={}
    for arm in ['process_value','process_zero','native_base']:
        selected=[r for r in valid if r['task'] in common and r['arm']==arm]
        costs=[r['physical_RPC'] or {} for r in selected]
        common_arms[arm]=dict(scored=len(selected),successes=sum(r['reward']==1 for r in selected),
            known_input_tokens=sum(c.get('known_input_tokens',0) for c in costs),
            known_output_tokens=sum(c.get('known_output_tokens',0) for c in costs),
            unknown_final_usage_requests=sum(c.get('requests',0)-c.get('valid_output_responses',0) for c in costs))
    sites=sum(r['steps'] for r in method);changes=sum(r['changed_token_choices'] for r in method)
    result=dict(at=study['at'],endpoint='http://127.0.0.1:18610/v1',model='Qwen3.5-35B-A3B',
        planned_local_trials=len(rows),valid_scored_trials=len(valid),arms=study['summaries']['local']['arms'],
        comparisons=comparisons,all_three_complete=dict(tasks=common,arms=common_arms),
        realized_interventions=dict(scored_method_trials=len(method),trials_with_any_changed_draw=sum(r['changed_token_choices']>0 for r in method),
            guidance_sites=sites,changed_draws=changes,changed_fraction=changes/sites if sites else None,
            weighted_mean_TV=sum(r['mean_TV']*r['steps'] for r in method)/sites if sites else None),
        validity=dict(all_resource_readbacks_verified=all(r['resources'] for r in valid),all_cleanup_complete=all(r['cleanup'] for r in valid),
            all_output_charge_verified=all(r['billing'] for r in valid)),
        conclusion='No demonstrated local advantage over native generation. Individual successes are not causal evidence; original study remains incomplete.',
        limitations=['In-progress exploratory snapshot; paired completion can depend on task duration.',
            'Changed draws compare distributions at the same method-state/uniform, not complete counterfactual task outcomes.',
            'Common-task costs are known lower bounds, include cached input, exclude live runs and diagnostics, and are not GPU seconds.'])
    path=ART/'local_prefix_value_evidence_round137_20261016.json'
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(result,indent=2)+'\n');temporary.replace(path)
    return result

if __name__=='__main__':
    result=analyze(json.loads((ART/'prefix_value_study_round128_20261016.json').read_text()))
    print(json.dumps({k:result[k] for k in ['at','valid_scored_trials','arms','realized_interventions','validity']},indent=2))
