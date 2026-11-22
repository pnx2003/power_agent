"""Replay actual coupling RNG and published tokens; disclose missing wire logs."""
import json
import math
from pathlib import Path
import random
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from power_agent.full_support_value_math_round138 import conditional_update,repair_native_proposal

ART=ROOT/'artifacts'

def main():
    manifest=json.loads((ART/'tb21_manifest_qwen35_full_support_pilot_round139_20261016.json').read_text());results=[]
    for row in manifest['rows']:
        outcome=Path(row['outcome']);o=json.loads(outcome.read_text())
        if row['arm']=='base80k':continue
        directory=outcome.parent/'agent';steps=[json.loads(l) for l in (directory/'full_support_value_steps.jsonl').read_text().splitlines()]
        events=[json.loads(l) for l in (directory/'cumulative_mcmc_events.jsonl').read_text().splitlines()];samples=[e for e in events if e.get('event')=='sample']
        by_generation={e['sample_id']:e for e in samples};prior_tokens=0;seeds={}
        for e in samples:seeds[e['sample_id']]=e['seed']+prior_tokens;prior_tokens+=len(e['completion_token_ids'])
        checked=0;mismatches=[]
        for generation,sample in by_generation.items():
            decisions={s['offset']:s for s in steps if s['generation']==generation};rng=random.Random(seeds[generation]);n=len(sample['completion_token_ids'])
            for start in range(0,n,64):
                rng.randrange(0,2**31-1);offset=min(start+64,n)-1
                if offset not in decisions:continue
                s=decisions[offset];accept=rng.random();residual=rng.random()
                chosen=repair_native_proposal(s['native_proposal'],s['candidate_token_ids'],s,accept,residual)
                expected=conditional_update(s['base_conditional'],s['process_values'],0. if row['arm']=='mass_zero' else 4.,s['update_kind'])
                consistent=chosen==s['selected_token']==sample['completion_token_ids'][offset]
                consistent &= all(math.isclose(a,b,abs_tol=1e-12) for a,b in zip(expected['guided_conditional'],s['guided_conditional']))
                index=s['candidate_token_ids'].index(chosen)
                consistent &= math.isclose(sample['proposal_logprobs'][offset],math.log(s['support_mass']*s['guided_conditional'][index]),abs_tol=1e-10)
                checked+=1
                if not consistent:mismatches.append(dict(generation=generation,offset=offset,rng_chosen=chosen,recorded_chosen=s['selected_token']))
        results.append(dict(task=row['task'],arm=row['arm'],logged_sites=len(steps),published_sites_checked=checked,
            unpublished_sites=sum(s['generation'] not in by_generation for s in steps),mismatches=mismatches,
            physical_wire_recording_available=(outcome.parent/'physical-rpc.jsonl').exists(),
            actual_output_charge=o.get('output_charge'),original_grade=o.get('raw_reward'),cleanup=o.get('cleanup_complete'),resources=o.get('actual_resources_verified')))
    result=dict(trials=results,all_replayed_consistent=all(not r['mismatches'] for r in results),
        scope='Reconstruct seeded client RNG from actual per-turn seed plus prior published token count. Recheck maximal-coupling draw, distribution, selected path token and recorded proposal density. Missing first-two wire data remain unknown; unpublished decisions not fabricated.')
    (ART/'full_support_pilot_mechanism_audit_round139_20261016.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
