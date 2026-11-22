"""Frozen early rule on fresh matched-control histories; no counterfactual output."""
from collections import defaultdict
from datetime import datetime,timezone
import json
from pathlib import Path

from power_agent.code_recipe_sampling_round157 import retained_mass

ART=Path('/cpfs01/pnx/power_agent/artifacts')
TAG='qwen35_singleton_length_screen_round269_20261017'


def rows(path):
    if path.exists():
        with path.open() as stream:
            for line in stream:
                if line.endswith('\n'):yield json.loads(line)


def main():
    manifest=json.loads((ART/f'tb21_manifest_{TAG}.json').read_text());records=[]
    for row in manifest['rows']:
        if row['arm']!='chunk_length_thought_control':continue
        directory=Path(row['outcome']).parent
        requests=list(rows(directory/'phase_recipe_requests_round190.jsonl'))
        if not requests:continue
        responses={r['serial']:r for r in rows(directory/'physical-rpc.jsonl')}
        groups=defaultdict(list)
        for r in requests:groups[r['reply_serial']].append(r)
        outcome=json.loads(Path(row['outcome']).read_text())
        for serial,group in groups.items():
            prior=group[0]['reply_prefix_ids'];tail=[];n=len(prior);first=None;close=None;role=False
            already_closed=248069 in prior
            unavailable=bool(prior) and not already_closed
            fallback=False;observed_code=0
            for request in group:
                native=request['payload']['sampling_params']['top_k']==-1
                if native:fallback=True
                response=responses.get(request['serial'])
                if response is None:continue
                meta=response['usage']
                for token,top in zip(meta['output_token_logprobs'],meta['output_top_logprobs'],strict=True):
                    if already_closed or role:break
                    identifier=int(token[1]);n+=1
                    if identifier==248069:
                        close=n;already_closed=True;break
                    if identifier in [248044,248046]:role=True;break
                    if not native:
                        _,count=retained_mass(top);observed_code+=1;tail=(tail+[count])[-256:]
                        if not unavailable and first is None and n<8192 and n%1024==0 and len(tail)==256 and all(c==1 for c in tail):first=n
            records.append(dict(task=row['task'],reply_serial=serial,phase=outcome.get('phase'),raw_Task_reward=outcome.get('raw_reward'),
                fresh_reply=not prior,initial_support_history_unavailable=unavailable,
                known_Code_thought_tokens=observed_code,first_early_rule_opportunity=first,
                natural_thought_close_at=close,actual_8192_fallback_requested=fallback,
                missing_response_serials=[r['serial'] for r in group if r['serial'] not in responses]))
    eligible=[r for r in records if not r['initial_support_history_unavailable']]
    opportunities=[r for r in eligible if r['first_early_rule_opportunity'] is not None]
    fallbacks=[r for r in eligible if r['actual_8192_fallback_requested']]
    result=dict(at=datetime.now(timezone.utc).isoformat(),observed_control_replies=len(records),
        evaluable_histories=len(eligible),unknown_initial_histories=len(records)-len(eligible),
        early_opportunities=len(opportunities),actual_fallback_replies=len(fallbacks),
        fallback_histories_with_earlier_rule_opportunity=sum(r['first_early_rule_opportunity'] is not None for r in fallbacks),
        opportunities=opportunities,records=records,new_model_calls=0,new_environment_calls=0,live_policy_changed=False,
        task_gain_proven=False,rule_frozen_before_current_formal_calls=True,analysis_preregistered_before_current_calls=False,
        scope='Read-only fixed1024/256 rule on every observed fresh matched-control history, including pending paths. '
              'This exploratory readback was specified after the first two completed Task outcomes; the rule itself was frozen before all current calls. An opportunity is an unexecuted conditional decision on an actual public prefix, not an alternate trajectory. '
              'Controls change at8192, so later Code behavior is censored; no false-negative/exhaustion or Task-gain conclusion. '
              'Different randomly drawn primary/control paths do not establish avoided loops. No score feeds actors.')
    (ART/'control_support_opportunities_round275_20261017.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='records'}))


if __name__=='__main__':main()
