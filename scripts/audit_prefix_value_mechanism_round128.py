"""Check real prefix decisions against wire probabilities and retained response tokens."""
import json
import math
from pathlib import Path

ROOT=Path('/cpfs01/pnx/power_agent');ART=ROOT/'artifacts'
TAGS=['qwen35_prefix_value_round127_20261016','qwen35_prefix_value_full_round128_20261016']

def main():
    results=[]
    for tag in TAGS:
        manifest=json.loads((ART/('tb21_manifest_'+tag+'.json')).read_text())
        for row in manifest['rows']:
            outcome_path=Path(row['outcome'])
            if not outcome_path.exists():continue
            outcome=json.loads(outcome_path.read_text())
            if outcome.get('phase')!='terminal':continue
            directory=outcome_path.parent;path=directory/'agent/online_value_steps.jsonl'
            steps=[json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
            ev=directory/'agent/cumulative_mcmc_events.jsonl'
            samples={e['sample_id']:e for line in ev.read_text().splitlines() if (e:=json.loads(line)).get('event')=='sample'} if ev.exists() else {}
            rpc=directory/'physical-rpc.jsonl'
            physical=[json.loads(line) for line in rpc.read_text().splitlines()] if rpc.exists() else []
            token_queries=[r['usage']['input_top_logprobs'][-1] for r in physical if r.get('requested_output')==0 and 'input_top_logprobs' in r.get('usage',{})]
            value_queries=[[v['input_token_logprobs'][-1][0] for v in r['usage']['rows']] for r in physical if r.get('requested_output')==0 and 'rows' in r.get('usage',{})]
            wire_consistent=True;retained=0;retained_consistent=True
            for i,s in enumerate(steps):
                entries=token_queries[i]
                wire_consistent &= s['candidate_token_ids']==[e[1] for e in entries]
                wire_consistent &= s['base_log_probabilities']==[e[0] for e in entries]
                wire_consistent &= s['critic_label_logprobs']==value_queries[i]
                sample=samples.get(s['generation'])
                if sample is not None:
                    retained+=1;offset=s['offset'];index=s['selected_index']
                    retained_consistent &= sample['completion_token_ids'][offset]==s['selected_token']
                    retained_consistent &= math.isclose(sample['base_logprobs'][offset],s['base_log_probabilities'][index],abs_tol=1e-12)
                    retained_consistent &= math.isclose(sample['proposal_logprobs'][offset],math.log(s['guided_probabilities'][index]),abs_tol=1e-12)
            results.append(dict(task=row['task'],arm=row['arm'],outcome=str(outcome_path),steps=len(steps),
                steps_in_recorded_responses=retained,unpublished_generation_steps=len(steps)-retained,
                wire_values_match=bool(wire_consistent),recorded_tokens_and_densities_match=bool(retained_consistent),
                published_response_ID_scope='Generation/sample IDs match in this controller; absent IDs are disclosed, not fabricated.'))
    result=dict(trials_checked=len(results),trials=results,all_checked_consistent=all(r['wire_values_match'] and r['recorded_tokens_and_densities_match'] for r in results),
                scope='Completed process trials only; direct physical prefill replies and recorded main-path outputs, not a task success claim.')
    (ART/'prefix_value_mechanism_audit_round128_20261016.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(trials_checked=result['trials_checked'],all_checked_consistent=result['all_checked_consistent']),indent=2))

if __name__=='__main__':main()
