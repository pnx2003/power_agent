"""Frozen-Qwen logit features for a task-held-out supervised prefix-value probe."""
import asyncio
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import sys

ROOT=Path('/cpfs01/pnx/power_agent');ART=ROOT/'artifacts';sys.path[:0]=[str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
from power_agent.prefix_value_decoding_round127 import PrefixValueLLM
from power_agent.native_prefill_scoring_round133 import next_token_logprobs
from scripts.shared_endpoint_actor_reservations import acquire,release

SOURCE=ART/'native_prefix_value_fidelity_round130_20261016'
DEST=ART/'learned_prefix_value_features_prefill_round133_20261016'
ENDPOINT='http://109.22.128.147:18600/v1'
ANCHORS=[32,33]+[1000+(199000*i)//255 for i in range(256)]

def save(path,d):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2)+'\n');tmp.replace(path)


async def main():
    DEST.mkdir(exist_ok=True)
    source=json.loads((SOURCE/'protocol.json').read_text())
    protocol=dict(registered_at=datetime.now(timezone.utc).isoformat(),source=str(SOURCE/'protocol.json'),anchors=ANCHORS,
        design='Frozen evaluator-context next-token log probabilities at258 fixed ordinary vocabulary IDs. Teacher-forced context+anchor batches of16, max_new_tokens=0, final input_token_logprobs only. No token_ids_logprob or generated critic tokens.',
        previous_partial_collection=str(ART/'learned_prefix_value_features_round131_20261016'),
        transport_change='Regenerate the full138 cases in this separate directory; do not silently mix99 old native queries with39 new prefill queries.',
        learning='One fixed L2 logistic readout,C=0.1. Per-row logit centering,then training-fold-only standardization. Five task folds by sorted task index modulo5; both old native seeds of a task stay together. No tuning or new online evaluation in this probe.',
        baseline='The original A/B zero-shot value on the same historical prefixes.',
        main267_policy_unchanged=True,endpoint=ENDPOINT)
    if not (DEST/'protocol.json').exists():save(DEST/'protocol.json',protocol)
    state_path=DEST/'state.json'
    previous=json.loads(state_path.read_text()) if state_path.exists() else {}
    costs=previous.get('costs') or dict(requests=0,responses=0,known_input_tokens=0,known_output_tokens=0)
    state=dict(pid=os.getpid(),phase='waiting_shared_slot',completed=0,planned=sum(c['eligible'] for c in source['cases']),costs=costs);save(state_path,state)
    claim=None
    while claim is None:
        claim=acquire(ENDPOINT,1,'learned-prefix-value-features-round131','prefix-value-features')
        if claim is None:await asyncio.sleep(5)
    os.environ.setdefault('OPENAI_API_KEY','local')
    model=PrefixValueLLM(model_name='Qwen/Qwen3.5-35B-A3B',api_base=ENDPOINT,tokenizer_path='/cpfs01/models/Qwen/Qwen3.5-35B-A3B',alpha=1.,proposal_temperature=1.,max_tokens=80000,mcmc_steps=0,direct_action_mode=False,action_prefill_mode=False)
    state['phase']='collecting_fixed_features'
    try:
        for case in source['cases']:
            if not case['eligible']:continue
            target=DEST/(case['candidate_id']+'.json')
            if target.exists():state['completed']+=1;continue
            model.process_task=(Path('/cpfs01/pnx/terminal-bench-2-1/tasks')/case['task']/'instruction.md').read_text();model.process_observations=case['observations']
            inputs,_=model._critic_inputs(case['partial_ids'],[case['next_token']])
            # Remove the forced A label: query the decision state before any label.
            context=inputs[0][:-1]
            def record(event):
                if event['event']=='request':
                    costs['requests']+=1
                    payload=event['payload'];inputs=payload['input_ids']
                    # Shared prefix is retained once; every wire sequence is
                    # reconstructed by appending its recorded final token.
                    event['payload']={k:v for k,v in payload.items() if k!='input_ids'}
                    event['payload']['shared_context_ids']=inputs[0][:-1]
                    event['payload']['appended_token_ids']=[ids[-1] for ids in inputs]
                else:
                    costs['responses']+=1
                    costs['known_input_tokens']+=sum(m['prompt_tokens'] for m in event['usage'])
                    costs['known_output_tokens']+=sum(m['completion_tokens'] for m in event['usage'])
                with (DEST/'physical-rpc.jsonl').open('a') as f:f.write(json.dumps(dict(candidate_id=case['candidate_id'],**event))+'\n')
            scores=await next_token_logprobs(model._client,model.api_base,context,ANCHORS,record=record)
            save(target,dict(candidate_id=case['candidate_id'],task=case['task'],seed=case['seed'],future_reward=case['future_reward_for_analysis_only'],logit_features=scores,critic_output_ids=[],transport='teacher_forced_prefill'))
            state.update(completed=state['completed']+1,costs=costs);save(DEST/'state.json',state)
        state.update(phase='complete',costs=costs)
    except BaseException as error:
        state.update(phase='error',error=dict(type=type(error).__name__,message=str(error)),costs=costs)
        raise
    finally:
        await model._client.aclose();release(claim['token'],'prefix_value_features_finished');save(DEST/'state.json',state)

if __name__=='__main__':asyncio.run(main())
