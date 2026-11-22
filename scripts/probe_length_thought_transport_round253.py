"""Registered scalar transport checks; no task/environment continuation."""
import argparse
import asyncio
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import sys

import httpx
from dotenv import load_dotenv

ROOT=Path('/cpfs01/pnx/power_agent')
SOURCE=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(SOURCE),str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
from power_agent.prefix_length_thought_recipe_round252 import PrefixLengthThoughtAgent
from power_agent.length_thought_audit_round252 import audit_length_thought_reply
from research.sampling.power_sampling import _Usage
from scripts.shared_endpoint_actor_reservations import acquire,release,snapshot,canonical_endpoint,process_live
from scripts.sampling_confirmation_round171 import endpoints_ready

ART=ROOT/'artifacts'
PREVIOUS='qwen35_native_public_progress_screen_round226_20261017'
FIXTURES=ART/'length_thought_transport_round253_20261017/fixtures.json'
PROMPT=('Return exactly this JSON and no other answer text: '
        '{"analysis":"ready","plan":"finish","commands":[],"task_complete":true}. '
        'No commands or external information are needed.')


def save(dest,name,data):
    path=dest/name
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data,indent=2)+'\n')
    temporary.replace(path)


def primary_settled(api):
    queue=json.loads((ART/f'tb21_queue_{PREVIOUS}.json').read_text())
    analysis=json.loads((ART/f'tb21_analysis_{PREVIOUS}.json').read_text())
    audit=json.loads((ART/f'sampling_mechanism_audit_{PREVIOUS}.json').read_text())
    rows=[r for r in queue['rows'] if r['endpoint']==api]
    outcomes={(r['task'],r['arm']):r for r in analysis['records']}
    checked={(r['task'],r['arm']):r['all_checked_consistent'] for r in audit['static_records']}
    return bool(rows) and all(r['phase']=='driver_terminal' and not process_live(r.get('pid'))
        and outcomes[r['task'],r['arm']]['phase']=='terminal'
        and outcomes[r['task'],r['arm']]['resources'] and outcomes[r['task'],r['arm']]['cleanup']
        and checked.get((r['task'],r['arm'])) is True for r in rows)


async def main(api,dest):
    dest.mkdir(parents=True,exist_ok=True)
    assert not (dest/'registration.json').exists(),'Inspect existing registered attempt; do not rerun calls.'
    fixtures=json.loads(FIXTURES.read_text())
    frozen=json.loads((FIXTURES.parent/'source_freeze.json').read_text())
    for item in frozen['files']:
        assert Path(item['path']).read_bytes()==Path(item['snapshot']).read_bytes()
    save(dest,'registration.json',dict(at=datetime.now(timezone.utc).isoformat(),api=api,
        source=str(SOURCE),fixtures=str(FIXTURES),arms=['length_thought_native','split_length_code_control'],
        cases=['fresh_short','saved_prefix8190_boundary'],short_new_token_cap=4096,
        boundary_new_token_cap=2050,model_reply_cap=80000,all_results_retained=True,
        original_retries='Every physical HTTP attempt recorded; no probe reruns.',
        no_task_or_verifier_execution=True,task_gain_proven=False))
    costs=dict(requests=0,responses=0,known_input_tokens=0,known_output_tokens=0)
    records=[];claim=None
    try:
        while claim is None:
            save(dest,'state.json',dict(at=datetime.now(timezone.utc).isoformat(),phase='waiting_endpoint',
                pid=os.getpid(),api=api,costs=costs))
            used=sum(r['slots'] for r in snapshot()['reservations'] if r['endpoint']==canonical_endpoint(api))
            if primary_settled(api) and used<4 and endpoints_ready(dict(rows=[dict(endpoint=api)])).get(api):
                claim=acquire(api,1,'length-thought-probe253-'+canonical_endpoint(api),'length-thought-transport')
                if claim and sum(r['slots'] for r in snapshot()['reservations']
                    if r['endpoint']==canonical_endpoint(api))>4:
                    release(claim['token']);claim=None
            if claim is None:
                await asyncio.sleep(30)
        load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
        manifest=json.loads((ART/f'tb21_manifest_{PREVIOUS}.json').read_text())
        row=next(r for r in manifest['rows'] if r['arm']=='code_recipe' and r['endpoint']==api)
        config=json.loads(Path(row['configuration']).read_text())
        for arm in ['split_length_code_control','length_thought_native']:
            for case in ['fresh_short','saved_prefix8190_boundary']:
                kwargs=dict(config['agent']['kwargs']);kwargs.update(api_base=api,experiment_arm=arm)
                model=PrefixLengthThoughtAgent(model_name=config['agent']['model_name'],logs_dir=dest,**kwargs)._llm
                wire=[];requests={}
                def append(event):
                    with (dest/'physical_rpc.jsonl').open('a') as stream:
                        stream.write(json.dumps(dict(arm=arm,case=case,**event))+'\n')
                async def before(request):
                    costs['requests']+=1;serial=costs['requests']
                    request.extensions['length_probe_serial']=serial
                    requests[serial]=json.loads(request.content)
                    append(dict(event='request',serial=serial,payload=requests[serial]))
                    save(dest,'state.json',dict(at=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),
                        phase='running',api=api,arm=arm,case=case,costs=costs))
                async def after(response):
                    await response.aread();serial=response.request.extensions['length_probe_serial']
                    data=response.json();costs['responses']+=1
                    append(dict(event='response',serial=serial,status=response.status_code,response=data))
                    if response.is_success:
                        meta=data['meta_info'];costs['known_input_tokens']+=meta['prompt_tokens']
                        costs['known_output_tokens']+=meta['completion_tokens']
                        wire.append(dict(payload=requests[serial],response=data))
                await model._client.aclose()
                prior=[] if case=='fresh_short' else fixtures['prior_reply_ids']
                async with httpx.AsyncClient(trust_env=False,timeout=300.,
                        event_hooks=dict(request=[before],response=[after])) as client:
                    model._client=client;charged_before=model.returned_budget.used
                    if case=='fresh_short':
                        response=await model.continue_action_response(prompt=PROMPT,message_history=[],
                            prefix_token_ids=[],prefix_base_logprobs=[],prefix_proposal_logprobs=[],
                            max_new_tokens=4096,sampling_temperature=.6,seed=2026106101)
                        dual=response.extra['dual_logprobs']
                        published=dict(completion_token_ids=response.completion_token_ids,
                            base_logprobs=dual['base_logprobs'],proposal_logprobs=dual['proposal_logprobs'])
                        status=response.extra['generation_status'];cap=4096
                    else:
                        model.phase_existing_reply_ids=list(prior)
                        ids,base,q,stopped=await model._generate_suffix_at_temperature(
                            fixtures['input_prompt_ids']+list(prior),2050,_Usage(),.6)
                        published=dict(completion_token_ids=ids,base_logprobs=base,proposal_logprobs=q)
                        status='natural_role_stop' if stopped else 'diagnostic_length_cap'
                        cap=len(prior)+2050
                audit=audit_length_thought_reply(wire,published,reply_cap=cap,prior=prior,
                                                enabled=arm=='length_thought_native')
                charged=model.returned_budget.used-charged_before
                assert audit['consistent'] and charged==len(published['completion_token_ids'])
                stages=model.phase_records
                qualified=(status=='complete' and any(s['phase']=='action' for s in stages)) if case=='fresh_short' else (
                    any(s['phase']=='long_thought' and s['prefix_reply_tokens']==8192 for s in stages))
                records.append(dict(arm=arm,case=case,qualified=qualified,status=status,audit=audit,
                    stages=stages,charged_tokens=charged,new_tokens=len(published['completion_token_ids'])))
                save(dest,'progress.json',dict(at=datetime.now(timezone.utc).isoformat(),records=records,costs=costs))
        release(claim['token']);released=claim['token'];claim=None
        assert not any(r['token']==released for r in snapshot()['reservations'])
        result=dict(at=datetime.now(timezone.utc).isoformat(),complete=True,endpoint=api,
            qualified=len(records)==4 and all(r['qualified'] for r in records),offline=False,
            diagnostic_actor_released=True,records=records,costs=costs,
            unknown_usage_requests=costs['requests']-costs['responses'],formal_task_calls=0,
            environment_calls=0,task_gain_proven=False,
            scope='Fixed controlled prompt and one saved public prefix, both arms retained. '
                  'Only transport/prefix8192 transition/density/accounting, no task efficacy. '
                  'A boundary continuation may remain partial at its diagnostic cap.')
        save(dest,'result.json',result)
        save(dest,'state.json',dict(at=result['at'],phase='terminal',costs=costs,qualified=result['qualified']))
        print(json.dumps({k:v for k,v in result.items() if k!='records'}),flush=True)
    except BaseException as error:
        save(dest,'state.json',dict(at=datetime.now(timezone.utc).isoformat(),phase='error',
            pid=os.getpid(),error=repr(error),costs=costs,records=records))
        raise
    finally:
        if claim:
            release(claim['token'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--endpoint',choices=['http://109.22.128.148:18600/v1','http://127.0.0.1:18610/v1'],required=True)
    parser.add_argument('--dest',type=Path,required=True)
    args=parser.parse_args()
    asyncio.run(main(args.endpoint,args.dest))
