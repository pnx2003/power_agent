"""Fixed historical prefix dataset, using one anchor-feature forward per prefix."""
import asyncio
import argparse
from datetime import datetime,timezone
import json
import math
import os
from pathlib import Path
import sys

ROOT=Path('/cpfs01/pnx/power_agent');sys.path[:0]=[str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
from power_agent.prefix_value_decoding_round127 import PrefixValueLLM,success_probability
from power_agent.native_prefill_scoring_round133 import next_token_logprobs
from scripts.shared_endpoint_actor_reservations import acquire,release
from harbor.agents.terminus_2.terminus_json_plain_parser import TerminusJSONPlainParser

ART=ROOT/'artifacts';DEST=ART/'dense_prefix_value_round135_20261016';ENDPOINT='http://109.22.128.147:18600/v1'
ANCHORS=[32,33]+[1000+(199000*i)//255 for i in range(256)]

def save(path,data):
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(data,indent=2)+'\n');temporary.replace(path)

def prepare(teacher_forced=False):
    path=DEST/'protocol.json'
    if path.exists():return json.loads(path.read_text())
    DEST.mkdir(exist_ok=True);source=json.loads((ART/'native_prefix_value_fidelity_round130_20261016/protocol.json').read_text());cases=[];parser=TerminusJSONPlainParser()
    for episode in source['cases']:
        directory=Path(episode['source_outcome']).parent/'agent'
        accepted=json.loads((directory/'accepted_state.json').read_text())['selected_sample_ids']
        events={e['sample_id']:e for line in (directory/'cumulative_mcmc_events.jsonl').open() if (e:=json.loads(line)).get('event')=='sample'}
        for turn in ([2,5,10,20] if teacher_forced else [0,2,5,10,20]):
            if turn>=len(accepted):continue
            event=events[accepted[turn]];observations=[]
            for sid in accepted[max(0,turn-3):turn]:
                prior=events[sid];parsed=parser.parse_response(prior['response'])
                observations.append(dict(commands=[c.keystrokes for c in parsed.commands] if not parsed.error else [],output=prior['terminal_output'][-3000:]))
            for offset in ([256,1024] if teacher_forced else [64,256,1024]):
                if len(event['completion_token_ids'])<=offset:continue
                cases.append(dict(candidate_id=f"{episode['candidate_id']}-turn{turn}-offset{offset}",trajectory_id=episode['candidate_id'],
                    task=episode['task'],seed=episode['seed'],source_outcome=episode['source_outcome'],turn_index=turn,offset=offset,
                    partial_ids=event['completion_token_ids'][:offset],next_token=event['completion_token_ids'][offset],observations=observations,
                    future_reward_for_analysis_only=episode['future_reward_for_analysis_only']))
    protocol=dict(registered_at=datetime.now(timezone.utc).isoformat(),source=str(ART/'native_prefix_value_fidelity_round130_20261016/protocol.json'),
        tasks=source['tasks'],anchors=ANCHORS,cases=cases,endpoint=ENDPOINT,
        selection=('All140 prior native episodes, fixed turns2/5/10/20 and offsets256/1024.' if teacher_forced else 'All140 prior native episodes, fixed turns0/2/5/10/20 and offsets64/256/1024, adding short-response coverage before any compiled feature collection.')+' No grade-based selection or future-length fractions.',
        transport=('Teacher-forced zero-generation anchor scoring, all409 cases in this separate directory; no mixing with compiled-feature transport.' if teacher_forced else 'Ordinary one-token critic generation with non-anchor logits masked and top258 returned. Row centering removes the changed normalization exactly. No token_ids_logprob or hidden-state transport.'),
        learning='C=.1 logistic readout; five original whole-task folds. Trajectory-balanced weights, training-fold-only normalization. No hyperparameter/seed search.',
        main267_policy_unchanged=True,online_deployment=False,
        limitation='Correlated prefixes are not independent future outcomes; labels describe historical native continuations. Not same-state counterfactual action values.')
    save(path,protocol);return protocol

async def main(teacher_forced=False):
    protocol=prepare(teacher_forced);state_path=DEST/'state.json';previous=json.loads(state_path.read_text()) if state_path.exists() else {}
    costs=previous.get('costs') or dict(requests=0,responses=0,known_input_tokens=0,known_output_tokens=0)
    state=dict(pid=os.getpid(),phase='waiting_patched_service',completed=0,planned=len(protocol['cases']),costs=costs);save(state_path,state)
    while not teacher_forced:
        activation=ART/'remote147_patch_activation_round134_20261016.json'
        if activation.exists() and json.loads(activation.read_text()).get('phase')=='runtime_patch_verified_and_resumed':break
        await asyncio.sleep(5)
    state['phase']='waiting_shared_slot';save(state_path,state);claim=None
    while claim is None:
        claim=acquire(ENDPOINT,1,'dense-prefix-value-round135-'+('prefill' if teacher_forced else 'compiled'),'prefix-value-features')
        if claim is None:await asyncio.sleep(3)
    os.environ.setdefault('OPENAI_API_KEY','local')
    model=PrefixValueLLM(model_name='Qwen/Qwen3.5-35B-A3B',api_base=ENDPOINT,tokenizer_path='/cpfs01/models/Qwen/Qwen3.5-35B-A3B',alpha=1.,proposal_temperature=1.,max_tokens=80000,mcmc_steps=0,direct_action_mode=False,action_prefill_mode=False)
    descriptor=json.loads((ART/'compiled_value_processors_round134_20261016.json').read_text())['anchor_features']
    state['phase']='collecting_fixed_features'
    try:
        pending=[]
        for case in protocol['cases']:
            if (DEST/(case['candidate_id']+'.json')).exists():state['completed']+=1
            else:pending.append(case)
        width=1 if teacher_forced else 4
        for start in range(0,len(pending),width):
            batch=pending[start:start+width];contexts=[]
            for case in batch:
                model.process_task=(Path('/cpfs01/pnx/terminal-bench-2-1/tasks')/case['task']/'instruction.md').read_text();model.process_observations=case['observations']
                inputs,_=model._critic_inputs(case['partial_ids'],[case['next_token']]);contexts.append(inputs[0][:-1])
            if teacher_forced:
                def record(event):
                    if event['event']=='request':
                        costs['requests']+=1;payload=event['payload'];inputs=payload['input_ids']
                        event['payload']={k:v for k,v in payload.items() if k!='input_ids'}
                        event['payload'].update(shared_context_ids=inputs[0][:-1],appended_token_ids=[ids[-1] for ids in inputs])
                    else:
                        costs['responses']+=1;costs['known_input_tokens']+=sum(m['prompt_tokens'] for m in event['usage']);costs['known_output_tokens']+=sum(m['completion_tokens'] for m in event['usage'])
                    with (DEST/'physical-rpc.jsonl').open('a') as f:f.write(json.dumps(dict(candidate_id=batch[0]['candidate_id'],**event))+'\n')
                scores=await next_token_logprobs(model._client,model.api_base,contexts[0],ANCHORS,record=record)
                extracted=[dict(zip(ANCHORS,scores,strict=True))];critic_ids=[[]]
            else:
                payload=dict(input_ids=contexts,custom_logit_processor=descriptor,return_logprob=True,logprob_start_len=-1,top_logprobs_num=len(ANCHORS),
                sampling_params=dict(max_new_tokens=1,temperature=1.,top_p=1.,top_k=-1,sampling_seed=2026101601,custom_params=dict(anchor_ids=ANCHORS)))
                costs['requests']+=1
                with (DEST/'physical-rpc.jsonl').open('a') as f:f.write(json.dumps(dict(event='request',candidate_ids=[c['candidate_id'] for c in batch],payload=payload))+'\n')
                response=await model._client.post(model.api_base+'/generate',json=payload,timeout=120.)
                response.raise_for_status();rows=response.json();assert len(rows)==len(batch)
                costs['responses']+=1;costs['known_input_tokens']+=sum(r['meta_info']['prompt_tokens'] for r in rows);costs['known_output_tokens']+=sum(r['meta_info']['completion_tokens'] for r in rows)
                with (DEST/'physical-rpc.jsonl').open('a') as f:f.write(json.dumps(dict(event='response',usage=[r['meta_info'] for r in rows]))+'\n')
                extracted=[{r[1]:r[0] for r in row['meta_info']['output_top_logprobs'][0]} for row in rows];critic_ids=[row['output_ids'] for row in rows]
                assert all(row['meta_info']['completion_tokens']==1 for row in rows)
            for case,features,output_ids in zip(batch,extracted,critic_ids,strict=True):
                assert set(features)==set(ANCHORS) and all(math.isfinite(x) for x in features.values())
                save(DEST/(case['candidate_id']+'.json'),dict(candidate_id=case['candidate_id'],trajectory_id=case['trajectory_id'],task=case['task'],seed=case['seed'],turn_index=case['turn_index'],offset=case['offset'],
                    future_reward=case['future_reward_for_analysis_only'],logit_features=[features[i] for i in ANCHORS],critic_output_ids=output_ids,AB_value=success_probability(features[32],features[33])))
            state['completed']+=len(batch);save(state_path,state)
        state['phase']='complete'
    except BaseException as error:
        state.update(phase='error',error=dict(type=type(error).__name__,message=str(error)));raise
    finally:
        await model._client.aclose();release(claim['token'],'dense_prefix_value_features_finished');save(state_path,state)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--teacher-forced',action='store_true');args=parser.parse_args()
    if args.teacher_forced:DEST=ART/'dense_prefix_value_prefill_round135_20261016'
    asyncio.run(main(args.teacher_forced))
