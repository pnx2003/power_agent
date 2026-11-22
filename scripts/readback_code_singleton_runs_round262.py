"""Offline singleton-support trigger and ideal same-logit escape bounds."""
from datetime import datetime,timezone
import json
import math
from pathlib import Path

from power_agent.code_recipe_sampling_round157 import retained_mass

ART=Path('/cpfs01/pnx/power_agent/artifacts')


def main():
    records=[]
    for tag in ['qwen35_screen_feedback_screen_round206_20261017','qwen35_native_feedback_screen_round215_20261017']:
        manifest=json.loads((ART/f'tb21_manifest_{tag}.json').read_text())
        for row in manifest['rows']:
            if row['arm']!='code_recipe':continue
            with (Path(row['outcome']).parent/'physical-rpc.jsonl').open() as stream:
                for line in stream:
                    response=json.loads(line);meta=response['usage'];params=response['sampling_params']
                    assert all(params[k]==v for k,v in dict(temperature=.6,presence_penalty=0.,top_p=.95,top_k=20).items())
                    raw,tops=meta['output_token_logprobs'],meta['output_top_logprobs']
                    counts=[];logq=[];native_upper=[];run=longest=0;first_run=None;trigger=None;close=None
                    for index,(selected,top) in enumerate(zip(raw,tops)):
                        if int(selected[1])==248069:close=index;break
                        mass,count=retained_mass(top);counts.append(count)
                        score=next(t[0] for t in top[:count] if int(t[1])==int(selected[1]))
                        logq.append(0. if count==1 else min(0.,score-math.log(mass)))
                        transformed=[.6*t[0] for t in top];maximum=max(transformed)
                        logden=maximum+math.log(math.fsum(math.exp(v-maximum) for v in transformed))
                        native_upper.append(min(0.,.6*score-logden))
                        run=run+1 if count==1 else 0;longest=max(longest,run)
                        if run>=256 and first_run is None:first_run=index+1
                        if (index+1)%1024==0 and run>=256 and trigger is None:trigger=index+1
                    exhausted=len(raw)==80000 and close is None
                    group='exhausted_unclosed' if exhausted else 'other_open_at8192' if len(counts)>=8192 else 'short_thought'
                    bound=None
                    if trigger is not None:
                        end=min(trigger+256,len(counts));n=end-trigger
                        cq=math.fsum(logq[trigger:end]);nu=math.fsum(native_upper[trigger:end])
                        bound=dict(next_logged_thought_tokens=n,
                            logged_suffix_all_singleton=bool(n) and all(c==1 for c in counts[trigger:end]),
                            estimated_Code_match_probability=math.exp(cq),
                            ideal_Native_match_probability_upper=math.exp(nu),
                            ideal_Native_leave_logged_suffix_lower=-math.expm1(nu),
                            ideal_Native_minus_Code_escape_lower=math.exp(cq)-math.exp(nu))
                    records.append(dict(study=tag,task=row['task'],request_serial=response['serial'],group=group,
                        thought_tokens=len(counts),max_singleton_run=longest,first_singleton256_end=first_run,
                        first_1024_boundary_with_latest256_singleton=trigger,escape_bound_at_trigger=bound))
    groups={}
    for group in sorted({r['group'] for r in records}):
        items=[r for r in records if r['group']==group]
        groups[group]=dict(returned_replies=len(items),with_singleton256_run=sum(r['first_singleton256_end'] is not None for r in items),
            with_chunk_boundary_trigger=sum(r['first_1024_boundary_with_latest256_singleton'] is not None for r in items),
            with_positive_ideal_escape_difference_bound=sum(bool(r['escape_bound_at_trigger']) and r['escape_bound_at_trigger']['ideal_Native_minus_Code_escape_lower']>0 for r in items))
    result=dict(at=datetime.now(timezone.utc).isoformat(),chunk_tokens=1024,singleton_run_tokens=256,
        exploratory_offline_census=True,rule_fixed_before_this_census=True,
        rule_chosen_after_round261=True,independent_preregistration=False,
        official_scores_used=False,records=records,groups=groups,
        new_model_calls=0,new_environment_calls=0,live_sampler_changed=False,task_gain_proven=False,
        mathematical_scope='For fixed logits with r=softmax(z/.6), p=softmax(z), '
            'p(a)<=r(a)^.6/sum_top64 r(v)^.6. Products bound matching a fixed logged '
            'nonclosing suffix under Native. This bounds leaving that specific suffix, '
            'not natural completion or task reward. Values use float32 telemetry and are '
            'numerical approximations; no guarantee across differing forward logits. '
            'Trigger uses past support only; next-token distributions are offline evaluation, not decision inputs.')
    (ART/'code_singleton_run_readback_round262_20261017.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='records'}))
    print(json.dumps(dict(exhausted_details=[r for r in records if r['group']=='exhausted_unclosed'])))


if __name__=='__main__':main()
