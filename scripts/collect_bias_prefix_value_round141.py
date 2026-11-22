"""Fixed1189-prefix critic features on local SGLang through ordinary logit_bias."""
import asyncio
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
from power_agent.biased_anchor_features_round141 import anchor_features
from power_agent.prefix_value_decoding_round127 import PrefixValueLLM,success_probability
from scripts.shared_endpoint_actor_reservations import acquire,release

ART=ROOT/'artifacts';DEST=ART/'dense_prefix_value_bias_round141_20261016';API='http://127.0.0.1:18610/v1'

def save(path,data):
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(data,indent=2)+'\n');temporary.replace(path)

async def main():
    proof=json.loads((ART/'biased_anchor_transport_proof_round141_20261016.json').read_text());assert proof['passed']
    DEST.mkdir(exist_ok=True);protocol_path=DEST/'protocol.json'
    if protocol_path.exists():protocol=json.loads(protocol_path.read_text())
    else:
        protocol=json.loads((ART/'dense_prefix_value_round135_20261016/protocol.json').read_text())
        protocol.update(registered_at=datetime.now(timezone.utc).isoformat(),endpoint=API,
            source_protocol=str(ART/'dense_prefix_value_round135_20261016/protocol.json'),
            transport='One generated critic token per prefix, uniform logit_bias100 on258 fixed anchors, top258 returned and centered. Standard API, no custom flag, arbitrary token query or server restart. Same fixed1189 historical cases; separate endpoint/transport directory.',
            learning='Same C=.1, original five task folds, trajectory-balanced training, nested training-task-only monotone calibration.',
            main267_policy_unchanged=True,round139_policy_unchanged=True,online_deployment=False)
        save(protocol_path,protocol)
    sp=DEST/'state.json';old=json.loads(sp.read_text()) if sp.exists() else {}
    costs=old.get('costs') or dict(requests=0,responses=0,known_input_tokens=0,known_output_tokens=0)
    state=dict(pid=os.getpid(),phase='waiting_one_local_slot',completed=0,planned=len(protocol['cases']),costs=costs)
    save(sp,state);claim=None
    while claim is None:
        claim=acquire(API,1,'fixed-dense-value-bias-round141','prefix-value-features')
        if claim is None:await asyncio.sleep(3)
    os.environ.setdefault('OPENAI_API_KEY','local')
    model=PrefixValueLLM(model_name='Qwen/Qwen3.5-35B-A3B',api_base=API,tokenizer_path='/cpfs01/models/Qwen/Qwen3.5-35B-A3B',
        alpha=1.,proposal_temperature=1.,max_tokens=80000,mcmc_steps=0,direct_action_mode=False,action_prefill_mode=False)
    state['phase']='collecting_fixed_features';save(sp,state)
    try:
        pending=[]
        for case in protocol['cases']:
            if (DEST/(case['candidate_id']+'.json')).exists():state['completed']+=1
            else:pending.append(case)
        for start in range(0,len(pending),4):
            batch=pending[start:start+4];contexts=[]
            for case in batch:
                model.process_task=(Path('/cpfs01/pnx/terminal-bench-2-1/tasks')/case['task']/'instruction.md').read_text()
                model.process_observations=case['observations'];inputs,_=model._critic_inputs(case['partial_ids'],[case['next_token']]);contexts.append(inputs[0][:-1])
            def record(event):
                if event['event']=='request':costs['requests']+=1
                else:
                    costs['responses']+=1;costs['known_input_tokens']+=sum(m['prompt_tokens'] for m in event['usage']);costs['known_output_tokens']+=sum(m['completion_tokens'] for m in event['usage'])
                with (DEST/'physical-rpc.jsonl').open('a') as stream:stream.write(json.dumps(dict(candidate_ids=[c['candidate_id'] for c in batch],**event))+'\n')
                save(sp,state)
            features,rows=await anchor_features(model._client,API,contexts,protocol['anchors'],record=record)
            for case,values,row in zip(batch,features,rows,strict=True):
                save(DEST/(case['candidate_id']+'.json'),dict(candidate_id=case['candidate_id'],trajectory_id=case['trajectory_id'],task=case['task'],seed=case['seed'],
                    turn_index=case['turn_index'],offset=case['offset'],future_reward=case['future_reward_for_analysis_only'],logit_features=values,
                    critic_output_ids=row['output_ids'],AB_value=success_probability(values[0],values[1]),transport='native_uniform_anchor_bias100'))
            state['completed']+=len(batch);save(sp,state)
        state['phase']='complete';save(sp,state)
    except BaseException as error:
        state.update(phase='error',error=dict(type=type(error).__name__,message=str(error)));save(sp,state);raise
    finally:await model._client.aclose();release(claim['token'],'fixed_bias_features_finished')

if __name__=='__main__':asyncio.run(main())
