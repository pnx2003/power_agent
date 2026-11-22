"""Audit completed contrast trials against actual native and short-view replies."""
from datetime import datetime,timezone
import json
import math
from pathlib import Path
import random
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from power_agent.full_support_value_math_round138 import conditional_update,repair_native_proposal
from power_agent.context_contrast_round145 import contrast_scores

ART=ROOT/'artifacts';TAG='qwen35_context_contrast_pilot_round146_20261016';STOPS={248044,248046}

def main():
    manifest=json.loads((ART/('tb21_manifest_'+TAG+'.json')).read_text());results=[]
    for row in manifest['rows']:
        path=Path(row['outcome']);outcome=json.loads(path.read_text()) if path.exists() else {}
        if outcome.get('phase')!='terminal':continue
        directory=path.parent;rpc=directory/'physical-rpc.jsonl'
        wire=[json.loads(l) for l in rpc.read_text().splitlines()] if rpc.exists() else []
        base=dict(task=row['task'],arm=row['arm'],reward=outcome.get('raw_reward'),resources=outcome.get('actual_resources_verified'),cleanup=outcome.get('cleanup_complete'),
            wire_responses=len(wire),known_input_tokens=sum(r['usage'].get('prompt_tokens',0) for r in wire),
            known_output_tokens=sum(r['usage'].get('completion_tokens',0) for r in wire),actor_output_charge=outcome.get('output_charge'),
            billing_verified=outcome.get('output_charge_verified'),physical_RPC=outcome.get('physical_RPC'))
        if row['arm']=='base80k':results.append(base);continue
        steps=[json.loads(l) for l in (directory/'agent/full_support_value_steps.jsonl').read_text().splitlines()]
        events=[json.loads(l) for l in (directory/'agent/cumulative_mcmc_events.jsonl').read_text().splitlines()]
        samples=[e for e in events if e.get('event')=='sample'];by_generation={e['sample_id']:e for e in samples}
        seeds={};prior=0
        for e in samples:seeds[e['sample_id']]=e['seed']+prior;prior+=len(e['completion_token_ids'])
        errors=[];checked=0
        for generation,sample in by_generation.items():
            decisions={s['offset']:s for s in steps if s['generation']==generation};rng=random.Random(seeds[generation]);n=len(sample['completion_token_ids'])
            for start in range(0,n,64):
                rng.randrange(0,2**31-1);offset=min(start+64,n)-1
                if offset not in decisions:continue
                s=decisions[offset];chosen=repair_native_proposal(s['native_proposal'],s['candidate_token_ids'],s,rng.random(),rng.random())
                beta=0. if row['arm']=='contrast_zero' else 4.
                q=conditional_update(s['base_conditional'],s['process_values'],beta,'exponential')['guided_conditional']
                consistent=chosen==s['selected_token']==sample['completion_token_ids'][offset]
                consistent &= all(math.isclose(a,b,abs_tol=1e-12) for a,b in zip(q,s['guided_conditional']))
                index=s['candidate_token_ids'].index(chosen)
                consistent &= math.isclose(sample['proposal_logprobs'][offset],math.log(s['support_mass']*q[index]),abs_tol=1e-10)
                checked+=1
                if not consistent:errors.append(dict(kind='rng_or_published_token_density',generation=generation,offset=offset))
        pairs=[];last_native=None
        for response in wire:
            usage=response['usage'];rows=usage.get('rows')
            is_short=(response.get('requested_output')==1 and rows and len(rows)==1 and rows[0].get('prompt_tokens')==64)
            if is_short:pairs.append((last_native,rows[0]))
            elif (response.get('requested_output') or 0)>0:last_native=usage
        wire_checked=0
        for s,(native,short) in zip(steps,pairs):
            entries=[r for r in native['output_top_logprobs'][-1] if r[1] not in STOPS]
            ids=[r[1] for r in entries];probabilities=[math.exp(r[0]) for r in entries];mass=sum(probabilities)
            p=[x/mass for x in probabilities];weak={r[1]:r[0] for r in short['output_top_logprobs'][0]}
            correct=ids==s['candidate_token_ids'] and s['native_proposal']==native['output_token_logprobs'][-1][1]
            correct &= math.isclose(mass,s['support_mass'],abs_tol=1e-12)
            correct &= all(math.isclose(a,b,abs_tol=1e-12) for a,b in zip(p,s['base_conditional']))
            weak_lp=[weak[a] for a in ids]
            correct &= weak_lp==s['critic_label_logprobs']
            scores=contrast_scores(p,weak_lp)
            correct &= all(math.isclose((score+2)/4,value,abs_tol=1e-12) for score,value in zip(scores,s['process_values']))
            wire_checked+=1
            if not correct:errors.append(dict(kind='actual_wire_native_or_density_score',generation=s['generation'],offset=s['offset']))
        if len(pairs)<len(steps):errors.append(dict(kind='missing_score_response',missing=len(steps)-len(pairs)))
        metadata=(outcome.get('actor_metadata') or {}).get('metadata',{}).get('full_support_value_round138',{})
        base.update(logged_sites=len(steps),changed_native_tokens=sum(s['changed_native_proposal'] for s in steps),
            published_sites_checked=checked,unpublished_sites=sum(s['generation'] not in by_generation for s in steps),
            actual_wire_score_sites_checked=wire_checked,uncommitted_score_responses=max(0,len(pairs)-len(steps)),
            known_short_view_generated_tokens=sum(short['completion_tokens'] for _,short in pairs),
            actor_short_view_generated_tokens=metadata.get('score_generated_tokens'),errors=errors)
        results.append(base)
    process_results=[r for r in results if r['arm']!='base80k']
    result=dict(at=datetime.now(timezone.utc).isoformat(),planned=len(manifest['rows']),terminal_checked=len(results),trials=results,
        process_trials_checked=len(process_results),
        all_mechanisms_checked_consistent=all(not r.get('errors') for r in process_results) if process_results else None,
        scope='Completed trials only. Check actual native top-k and short-view replies, exact score mapping, seeded coupling, published tokens/densities and physical usage. Unpublished decisions and uncommitted replies remain separate; unknown final usage is not zero.')
    path=ART/'context_contrast_pilot_mechanism_audit_round146_20261016.json';temp=path.with_suffix('.tmp');temp.write_text(json.dumps(result,indent=2)+'\n');temp.replace(path)
    print(json.dumps({k:v for k,v in result.items() if k not in ['trials','scope']},indent=2))
    return result

if __name__=='__main__':main()
