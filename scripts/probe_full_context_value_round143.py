"""Same fixed138 historical states, full native context versus compact critic."""
import asyncio
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import sys
import tomllib

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
from power_agent.biased_anchor_features_round141 import anchor_features
from power_agent.full_context_value_round143 import review_context
from power_agent.prefix_value_decoding_round127 import PrefixValueLLM,success_probability
from research.sampling.power_sampling import render_qwen_chat
from scripts.shared_endpoint_actor_reservations import acquire,release

ART=ROOT/'artifacts';DEST=ART/'full_context_value_fidelity_round143_20261016';API='http://127.0.0.1:18610/v1'

def save(path,data):
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(data,indent=2)+'\n');temporary.replace(path)

def analyze(protocol):
    records=[json.loads((DEST/(c['candidate_id']+'.json')).read_text()) for c in protocol['cases'] if c['eligible']]
    summaries={}
    for key in ['full_value','compact_value']:
        positives=[r[key] for r in records if r['future_reward']==1];negative=[r[key] for r in records if r['future_reward']==0]
        pairs=[]
        for task in protocol['tasks']:
            rs=[r for r in records if r['task']==task]
            if len(rs)==2 and rs[0]['future_reward']!=rs[1]['future_reward']:
                good=next(r for r in rs if r['future_reward']==1);bad=next(r for r in rs if r['future_reward']==0)
                pairs.append(dict(task=task,success_value=good[key],failure_value=bad[key],correct=good[key]>bad[key],tie=good[key]==bad[key]))
        summaries[key]=dict(AUC=sum((a>b)+.5*(a==b) for a in positives for b in negative)/(len(positives)*len(negative)),
            Brier=sum((r[key]-r['future_reward'])**2 for r in records)/len(records),mixed_pairs=len(pairs),correct=sum(p['correct'] for p in pairs),ties=sum(p['tie'] for p in pairs),pairs=pairs)
    result=dict(at=datetime.now(timezone.utc).isoformat(),complete=True,rows=len(records),comparisons=summaries,records=records,
        scope='Historical different-native-seed states, noisy realized futures; not identical-state action values, a calibrated error bound or new task grades. New review prompt and full context change together.')
    save(DEST/'analysis.json',result);return result

async def main():
    DEST.mkdir(exist_ok=True);pp=DEST/'protocol.json'
    if pp.exists():protocol=json.loads(pp.read_text())
    else:
        protocol=json.loads((ART/'native_prefix_value_fidelity_round130_20261016/protocol.json').read_text())
        protocol.update(registered_at=datetime.now(timezone.utc).isoformat(),endpoint=API,
            estimator='Full native conditioning messages, original fitted context window, exact unfinished256-token prefix and next token; explicit unfinished/unexecuted review suffix. Compared to a fresh compact critic in the same biased-label batch.',
            historical_remaining_wall_clock_known=False,model_updates=0,original267_unchanged=True,round139_unchanged=True,
            selection='Same138 eligible cases from the previously fixed140 episodes, no outcome-based reselection or prompt sweep.',
            transport='Uniform bias100 onA/B, one unused critic token per estimator per prefix, all outputs charged separately. No custom processor, unsafe token-id query or alternative agent continuation.')
        save(pp,protocol)
    sp=DEST/'state.json';previous=json.loads(sp.read_text()) if sp.exists() else {}
    costs=previous.get('costs') or dict(requests=0,responses=0,known_input_tokens=0,known_output_tokens=0)
    state=dict(pid=os.getpid(),phase='waiting_one_local_slot',completed=0,planned=sum(c['eligible'] for c in protocol['cases']),costs=costs);save(sp,state)
    claim=None
    while claim is None:
        claim=acquire(API,1,'full-context-value-fidelity-round143','prefix-value-fidelity')
        if claim is None:await asyncio.sleep(3)
    os.environ.setdefault('OPENAI_API_KEY','local')
    model=PrefixValueLLM(model_name='Qwen/Qwen3.5-35B-A3B',api_base=API,tokenizer_path='/cpfs01/models/Qwen/Qwen3.5-35B-A3B',
        alpha=1.,proposal_temperature=1.,max_tokens=80000,mcmc_steps=0,direct_action_mode=False,action_prefill_mode=False)
    state['phase']='scoring_fixed_full_contexts';save(sp,state)
    try:
        for case in protocol['cases']:
            if not case['eligible']:continue
            target=DEST/(case['candidate_id']+'.json')
            if target.exists():state['completed']+=1;continue
            directory=Path(case['source_outcome']).parent/'agent'
            events=[json.loads(l) for l in (directory/'cumulative_mcmc_events.jsonl').read_text().splitlines()]
            root=next(e for e in events if e.get('event')=='root_snapshot');samples={e['sample_id']:e for e in events if e.get('event')=='sample'}
            accepted=json.loads((directory/'accepted_state.json').read_text())['selected_sample_ids'];messages=list(root['initial_messages'])
            for sid in accepted[:case['turn_index']]:
                earlier=samples[sid];messages.extend([dict(role='user',content=earlier['input_prompt']),dict(role='assistant',content=earlier['response'])])
            current=samples[case['sample_id']];messages.append(dict(role='user',content=current['input_prompt']))
            native=model.tokenizer.encode(render_qwen_chat(messages),add_special_tokens=False).ids
            budget=current['context_budget'];native,truncated=model._fit_prompt_ids(native,context_limit=budget['context_limit'],max_new_tokens=80000)
            assert truncated==budget['truncated_prompt_tokens']
            task_dir=Path('/cpfs01/pnx/terminal-bench-2-1/tasks')/case['task'];task=tomllib.loads((task_dir/'task.toml').read_text())
            resources=dict(original_agent_timeout_seconds=task.get('agent',{}).get('timeout_sec'),remaining_wall_seconds=None,
                note='Historical clock at this partial-token position is not logged; do not assume a fresh budget.')
            full=review_context(model.tokenizer,native+case['partial_ids'],case['next_token'],resources)
            model.process_task=(task_dir/'instruction.md').read_text();model.process_observations=case['observations']
            compact,_=model._critic_inputs(case['partial_ids'],[case['next_token']]);compact=compact[0][:-1]
            def record(event):
                if event['event']=='request':costs['requests']+=1
                else:
                    costs['responses']+=1;costs['known_input_tokens']+=sum(m['prompt_tokens'] for m in event['usage']);costs['known_output_tokens']+=sum(m['completion_tokens'] for m in event['usage'])
                with (DEST/'physical-rpc.jsonl').open('a') as stream:stream.write(json.dumps(dict(candidate_id=case['candidate_id'],**event))+'\n')
                save(sp,state)
            features,rows=await anchor_features(model._client,API,[full,compact],[32,33],record=record)
            save(target,dict(candidate_id=case['candidate_id'],task=case['task'],seed=case['seed'],future_reward=case['future_reward_for_analysis_only'],
                full_value=success_probability(*features[0]),compact_value=success_probability(*features[1]),
                full_context_length=len(full),compact_context_length=len(compact),resource_clock_known=False))
            state['completed']+=1;save(sp,state)
        state['phase']='complete';save(sp,state);result=analyze(protocol)
        print(json.dumps({k:{m:v for m,v in value.items() if m!='pairs'} for k,value in result['comparisons'].items()},indent=2))
    except BaseException as error:
        state.update(phase='error',error=dict(type=type(error).__name__,message=str(error)));save(sp,state);raise
    finally:await model._client.aclose();release(claim['token'],'full_context_fidelity_finished')

if __name__=='__main__':asyncio.run(main())
