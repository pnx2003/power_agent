"""Same-forward Code proposal entropy and censored natural-close diagnostics."""
from collections import defaultdict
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
            path=Path(row['outcome']).parent/'physical-rpc.jsonl'
            with path.open() as stream:
                for line in stream:
                    response=json.loads(line);meta=response['usage']
                    raw,tops=meta.get('output_token_logprobs',[]),meta.get('output_top_logprobs',[])
                    assert len(raw)==len(tops)
                    entropy=[];censored=visible=early=0;first=None;close=None
                    close_mass=kept_mass=0.
                    for position,(selected,top) in enumerate(zip(raw,tops)):
                        if int(selected[1])==248069:
                            close=position
                            break
                        mass,count=retained_mass(top)
                        weighted=math.fsum(math.exp(t[0])*t[0] for t in top[:count])
                        entropy.append(math.log(mass)-weighted/mass)
                        end=next(((index,entry) for index,entry in enumerate(top) if int(entry[1])==248069),None)
                        if end is None:continue
                        visible+=1;prob=math.exp(end[1][0]);close_mass+=prob
                        if end[0]<count:
                            kept_mass+=prob/mass
                        else:
                            censored+=1;early+=position<1024
                            if first is None:first=position
                    exhausted=len(raw)==80000 and close is None
                    group='exhausted_unclosed' if exhausted else 'other_open_at8192' if len(entropy)>=8192 else 'short_thought'
                    records.append(dict(study=tag,task=row['task'],request_serial=response['serial'],
                        group=group,returned_tokens=len(raw),thought_positions_before_close=len(entropy),
                        natural_close_position=close,close_visible_in_top64_positions=visible,
                        censored_close_positions=censored,censored_first1024=early,
                        first_censored_prefix_tokens=first,
                        sum_observed_unfiltered_tempered_close_mass=close_mass,
                        sum_observed_actual_code_close_mass=kept_mass,
                        mean_actual_code_proposal_entropy=(math.fsum(entropy)/len(entropy) if entropy else None),
                        first1024_proposal_entropy=(math.fsum(entropy[:1024])/len(entropy[:1024]) if entropy else None),
                        final512_proposal_entropy=(math.fsum(entropy[-512:])/len(entropy[-512:]) if entropy else None)))
    groups={}
    for group in sorted({r['group'] for r in records}):
        items=[r for r in records if r['group']==group]
        groups[group]=dict(returned_replies=len(items),
            replies_with_any_censored_close=sum(r['censored_close_positions']>0 for r in items),
            replies_with_censoring_in_first1024=sum(r['censored_first1024']>0 for r in items),
            thought_positions=sum(r['thought_positions_before_close'] for r in items),
            censored_close_positions=sum(r['censored_close_positions'] for r in items))
    result=dict(at=datetime.now(timezone.utc).isoformat(),actual_returned_Code_replies=len(records),
        distinct_tasks=len({r['task'] for r in records}),groups=groups,records=records,
        new_model_calls=0,new_environment_calls=0,live_policy_changed=False,task_gain_proven=False,
        scope='Only installed Code joint-filter support and its normalized proposal entropy reconstructed numerically '
              'from same-forward float32 top64 telemetry; tiny roundoff negatives may occur. This is not unrestricted model entropy or task value. '
              'Close-probability sums along observed histories are descriptive, not counterfactual '
              'completion probabilities. A censored close is a support event, not a proven failure cause. '
              'All returned RPCs included; unreturned usage excluded explicitly; no official grades used.')
    (ART/'code_thought_support_readback_round261_20261017.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='records'}))
    print(json.dumps(dict(exhausted_details=[r for r in records if r['group']=='exhausted_unclosed'])))


if __name__=='__main__':main()
