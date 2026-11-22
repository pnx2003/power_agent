"""Describe where changed token draws occur; no causal task-benefit inference."""
from collections import Counter
import json
from pathlib import Path

ROOT=Path('/cpfs01/pnx/power_agent');ART=ROOT/'artifacts'

def main():
    tokenizer=json.loads(Path('/cpfs01/models/Qwen/Qwen3.5-35B-A3B/tokenizer.json').read_text())
    close=next(t['id'] for t in tokenizer['added_tokens'] if t['content']=='</think>')
    cases=[];counts=Counter();sites=Counter()
    for tag in ['qwen35_prefix_value_round127_20261016','qwen35_prefix_value_full_round128_20261016']:
        manifest=json.loads((ART/('tb21_manifest_'+tag+'.json')).read_text())
        for row in manifest['rows']:
            if row['arm']!='process_value':continue
            path=Path(row['outcome']);outcome=json.loads(path.read_text()) if path.exists() else {}
            if outcome.get('phase')!='terminal':continue
            steps_path=path.parent/'agent/online_value_steps.jsonl'
            steps=[json.loads(l) for l in steps_path.read_text().splitlines()] if steps_path.exists() else []
            epath=path.parent/'agent/cumulative_mcmc_events.jsonl'
            samples={e['sample_id']:e for l in epath.read_text().splitlines() if (e:=json.loads(l)).get('event')=='sample'}
            for s in steps:
                sample=samples.get(s['generation']);offset=s['offset']
                phase=('response_json' if close in sample['completion_token_ids'][:offset] else 'native_reasoning') if sample else 'unpublished_generation'
                if s['selected_token']==close:phase='closes_thinking'
                sites[phase]+=1;cumulative=0
                for i,p in enumerate(s['base_probabilities_on_support']):
                    cumulative+=p
                    if s['uniform']<cumulative:break
                if i!=s['selected_index']:
                    counts[phase]+=1;cases.append(dict(task=row['task'],phase=phase,generation=s['generation'],offset=offset,
                        ordinary_token=s['candidate_text'][i],guided_token=s['candidate_text'][s['selected_index']],
                        ordinary_value=s['process_values'][i],guided_value=s['process_values'][s['selected_index']],
                        official_reward=outcome.get('raw_reward')))
    result=dict(completed_process_value_trials_only=True,guidance_sites=dict(sites),changed_choices=dict(counts),cases=cases,
        scope='Native closing-thought token separates reasoning from JSON. Changed local draws are compared using the same uniform. Word changes and final outcomes do not by themselves establish causality; unpublished generations remain separate.')
    (ART/'prefix_value_phase_diagnostic_round129_20261016.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(guidance_sites=dict(sites),changed_choices=dict(counts)),indent=2))

if __name__=='__main__':main()
