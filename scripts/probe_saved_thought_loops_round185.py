"""Paired diagnostic continuations of every previously identified80k loop."""
import asyncio
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import httpx
from tokenizers import Tokenizer

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path[:0]=[str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
from power_agent.loop_aware_recipe_round183 import LoopAwareRecipeLLM,thought_loop_parameters
from power_agent.incremental_mcmc_power_smc import DualLogprobProposalLLM
from scripts.audit_loop_aware_recipe_round184 import audit_chunked_reply
from scripts.shared_endpoint_actor_reservations import acquire,release
from research.sampling.power_sampling import _Usage

DEST=ROOT/'artifacts/saved_thought_loop_diagnostic_round185_20261016'
API='http://109.22.128.148:18600/v1'


def save(name,value):
    (DEST/name).write_text(json.dumps(value,indent=2)+'\n')


async def main():
    DEST.mkdir(exist_ok=True)
    if (DEST/'protocol.json').exists():
        raise RuntimeError('Diagnostic already registered; inspect recorded results before further calls')
    original=ROOT/'artifacts/loop_aware_recipe_round183_20261016/offline_replay.json'
    cases=json.loads(original.read_text())['exhausted80000_samples']
    manifest=json.loads((ROOT/'artifacts/tb21_manifest_qwen35_two_endpoint_sampling_round162_20261016.json').read_text())
    contexts=[]
    for case in cases:
        row=next(r for r in manifest['rows'] if r['task']==case['task'] and r['arm']==case['arm'])
        agent=Path(row['outcome']).parent/'agent'
        sample=next(json.loads(line) for line in (agent/'cumulative_mcmc_events.jsonl').open()
                    if json.loads(line).get('event')=='sample' and json.loads(line).get('sample_id')==case['sample_id'])
        trajectory=json.loads((agent/'trajectory.json').read_text())
        step=next(s for s in trajectory['steps']
                  if s.get('metrics',{}).get('completion_token_ids')==sample['completion_token_ids'])
        prior=sample['completion_token_ids'][:case['first_trigger_at_tokens']]
        assert thought_loop_parameters(prior,248069)[0]['temperature']==1.
        contexts.append(dict(source=str(agent),source_arm=case['arm'],sample_id=case['sample_id'],
            prompt_ids=step['metrics']['prompt_token_ids'],reply_prefix_ids=prior))
    save('contexts.json',contexts)
    save('protocol.json',dict(at=datetime.now(timezone.utc).isoformat(),endpoint=API,
        cases=[{k:v for k,v in c.items() if k not in ['prompt_ids','reply_prefix_ids']} for c in contexts],
        source=str(original),all_four_exhausted_loops_included=True,
        arms=['chunked_coding_control','loop_intervention'],counterbalanced_order=True,
        new_tokens_per_continuation=2048,chunk_size=1024,max_requests=16,max_output_tokens=16384,
        same_recorded_model_prefix_in_both_arms=True,all_continuations_retained=True,
        no_output_selected_or_executed=True,environment_calls=0,formal_task_calls=0,
        diagnostics=['thought_closed','open_thought_repeat_count','suffix_repeat_count','generation_status'],
        scope='Exploratory intervention on fixed public development prefixes; no independent task success or effect-size claim.'))
    claim=None
    while claim is None:
        claim=acquire(API,1,'saved-thought-loop-diagnostic-round185','recipe-transport')
        if claim is None:await asyncio.sleep(3)
    tokenizer=Tokenizer.from_file('/cpfs01/models/Qwen/Qwen3.5-35B-A3B/tokenizer.json')
    costs=dict(requests=0,responses=0,known_input_tokens=0,known_output_tokens=0)
    records=[]
    try:
        async with httpx.AsyncClient(trust_env=False,timeout=180.) as client:
            for case_index,context in enumerate(contexts):
                order=[False,True] if case_index%2==0 else [True,False]
                for enabled in order:
                    model=object.__new__(LoopAwareRecipeLLM)
                    model.enable_code_recipe=True
                    model.loop_intervention_enabled=enabled
                    model.loop_chunk_size=1024
                    model.loop_think_end_id=248069
                    model.loop_existing_reply_ids=context['reply_prefix_ids']
                    model.loop_decisions=[]
                    model.loop_emit=lambda r:None
                    model.recipe_records=[]
                    model.recipe_emit=lambda r:None
                    model.stop_token_ids=[248044,248046]
                    charges,wire=[],[]
                    model.returned_budget=SimpleNamespace(allowance=lambda n:n,charge=charges.append)
                    async def generate(payload):
                        costs['requests']+=1
                        save('state.json',dict(phase='running',case=case_index,intervention=enabled,costs=costs,records=records))
                        response=await client.post(API.removesuffix('/v1')+'/generate',json=payload)
                        response.raise_for_status()
                        data=response.json();meta=data['meta_info'];costs['responses']+=1
                        costs['known_input_tokens']+=meta['prompt_tokens']
                        costs['known_output_tokens']+=meta['completion_tokens']
                        event=dict(case=case_index,intervention=enabled,payload=payload,response=data)
                        wire.append(event)
                        with (DEST/'physical-rpc.jsonl').open('a') as stream:stream.write(json.dumps(event)+'\n')
                        return data
                    model._post_generate=generate
                    prefix=context['prompt_ids']+context['reply_prefix_ids']
                    ids,base,q,stopped=await model._generate_suffix_at_temperature(prefix,2048,_Usage(),.6)
                    published=dict(completion_token_ids=ids,base_logprobs=base,proposal_logprobs=q)
                    audit=audit_chunked_reply(wire,published,chunk_size=1024,reply_cap=2048,
                        intervention=enabled,reply_prefix_ids=context['reply_prefix_ids'])
                    assert audit['consistent'] and sum(charges)==len(ids)
                    full=context['reply_prefix_ids']+ids
                    _,repeats=thought_loop_parameters(full,248069)
                    tail=ids[-512:]
                    suffix_repeats=max(Counter(tuple(tail[i:i+8]) for i in range(len(tail)-7)).values(),default=0)
                    _,_,status=DualLogprobProposalLLM._generation_content(tokenizer.decode(full,skip_special_tokens=False),stopped)
                    records.append(dict(case=case_index,source_arm=context['source_arm'],sample_id=context['sample_id'],
                        intervention=enabled,new_tokens=len(ids),thought_closed=248069 in full,
                        open_thought_repeat_count=repeats,suffix_repeat_count=suffix_repeats,generation_status=status,
                        audit=audit,decisions=model.loop_decisions,**published))
                    save('state.json',dict(phase='running',costs=costs,records=records))
                    print(json.dumps({k:v for k,v in records[-1].items()
                        if k not in ['completion_token_ids','base_logprobs','proposal_logprobs','decisions']}),flush=True)
        save('result.json',dict(at=datetime.now(timezone.utc).isoformat(),complete=True,costs=costs,records=records,
            task_gain_proven=False,formal_task_calls=0,environment_calls=0,
            scope='All fixed-prefix continuations retained, none selected or executed. These correlated development diagnostics are not independent benchmark task successes.'))
        save('state.json',dict(phase='terminal',costs=costs,records=records))
    except BaseException as error:
        save('state.json',dict(phase='error',error=repr(error),costs=costs,records=records))
        raise
    finally:release(claim['token'])


if __name__=='__main__':asyncio.run(main())
