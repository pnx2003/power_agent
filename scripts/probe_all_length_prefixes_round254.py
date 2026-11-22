"""All predeclared long-thought prefixes, retaining both diagnostic arms."""
import asyncio
from datetime import datetime,timezone
import json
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
from scripts.shared_endpoint_actor_reservations import acquire,release,snapshot,canonical_endpoint
from scripts.probe_length_thought_transport_round253 import save,primary_settled
from harbor.agents.terminus_2.terminus_json_plain_parser import TerminusJSONPlainParser

ART=ROOT/'artifacts'
DEST=ART/'length_thought_all_prefixes_round254_20261017'
API='http://109.22.128.148:18600/v1'


def action_status(ids,tokenizer):
    closed=248069 in ids
    parsed=False
    if closed:
        tail=ids[ids.index(248069)+1:]
        tail=[i for i in tail if i not in [248044,248046]]
        text=tokenizer.decode(tail,skip_special_tokens=False)
        parsed=not bool(TerminusJSONPlainParser().parse_response(text).error)
    return dict(natural_thought_close=closed,natural_role_stop=any(i in [248044,248046] for i in ids),
                valid_action_parsed=parsed)


async def main():
    protocol=json.loads((DEST/'protocol.json').read_text())
    assert not (DEST/'launch.json').exists(),'Inspect live/completed registered attempt; do not replay.'
    for f in protocol['frozen_sources']:
        assert Path(f['path']).read_bytes()==Path(f['snapshot']).read_bytes()
    assert primary_settled(API)
    used=lambda:sum(r['slots'] for r in snapshot()['reservations'] if r['endpoint']==canonical_endpoint(API))
    assert used()<4
    claim=acquire(API,1,'length-thought-all-prefixes254','length-thought-diagnostic')
    assert claim is not None
    costs=dict(requests=0,responses=0,known_input_tokens=0,known_output_tokens=0)
    records=[]
    try:
        assert used()<=4
        save(DEST,'launch.json',dict(at=datetime.now(timezone.utc).isoformat(),pid=__import__('os').getpid(),
            source=str(SOURCE),endpoint=API,all_inputs_registered_before_calls=True))
        load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
        m=json.loads((ART/'tb21_manifest_qwen35_native_public_progress_screen_round226_20261017.json').read_text())
        row=next(r for r in m['rows'] if r['endpoint']==API and r['arm']=='code_recipe')
        config=json.loads(Path(row['configuration']).read_text())
        fixtures=json.loads((DEST/'fixtures.json').read_text())['records']
        tokenizer=None
        for fixture in fixtures:
            if fixture['reuse_existing_pair']:
                continue
            for arm in fixture['arm_order']:
                kwargs=dict(config['agent']['kwargs']);kwargs.update(api_base=API,experiment_arm=arm)
                model=PrefixLengthThoughtAgent(model_name=config['agent']['model_name'],logs_dir=DEST,**kwargs)._llm
                tokenizer=model.base_tokenizer
                wire=[];requests={}
                def append(event):
                    with (DEST/'physical_rpc.jsonl').open('a') as f:
                        f.write(json.dumps(dict(prefix_key=fixture['key'],arm=arm,**event))+'\n')
                async def before(request):
                    costs['requests']+=1;serial=costs['requests'];request.extensions['prefix_probe_serial']=serial
                    requests[serial]=json.loads(request.content)
                    append(dict(event='request',serial=serial,payload=requests[serial]))
                    save(DEST,'state.json',dict(at=datetime.now(timezone.utc).isoformat(),phase='running',
                        prefix_key=fixture['key'],arm=arm,costs=costs,completed_new_paths=len(records)))
                async def after(response):
                    await response.aread();serial=response.request.extensions['prefix_probe_serial']
                    data=response.json();costs['responses']+=1
                    append(dict(event='response',serial=serial,status=response.status_code,response=data))
                    if response.is_success:
                        meta=data['meta_info'];costs['known_input_tokens']+=meta['prompt_tokens']
                        costs['known_output_tokens']+=meta['completion_tokens']
                        wire.append(dict(payload=requests[serial],response=data))
                await model._client.aclose()
                prior=fixture['prior_reply_ids'];model.phase_existing_reply_ids=list(prior)
                async with httpx.AsyncClient(trust_env=False,timeout=300.,
                        event_hooks=dict(request=[before],response=[after])) as client:
                    model._client=client;before_charge=model.returned_budget.used
                    ids,base,q,stopped=await model._generate_suffix_at_temperature(
                        fixture['input_prompt_ids']+prior,2050,_Usage(),.6)
                published=dict(completion_token_ids=ids,base_logprobs=base,proposal_logprobs=q)
                audit=audit_length_thought_reply(wire,published,reply_cap=len(prior)+2050,prior=prior,
                                                enabled=arm=='length_thought_native')
                charged=model.returned_budget.used-before_charge
                assert audit['consistent'] and charged==len(ids)
                records.append(dict(prefix_key=fixture['key'],arm=arm,reused=False,
                    new_tokens=len(ids),charged_tokens=charged,audit=audit,stages=model.phase_records,
                    **action_status(ids,tokenizer)))
                save(DEST,'progress.json',dict(at=datetime.now(timezone.utc).isoformat(),records=records,new_costs=costs))
        old=ART/'length_thought_transport_round253_20261017/remote148'
        previous=json.loads((old/'result.json').read_text())
        reused_key=next(f['key'] for f in fixtures if f['reuse_existing_pair'])
        selected={r['arm']:r for r in previous['records'] if r['case']=='saved_prefix8190_boundary'}
        old_ids={arm:[] for arm in selected}
        reused_costs=dict(requests=0,responses=0,known_input_tokens=0,known_output_tokens=0)
        with (old/'physical_rpc.jsonl').open() as f:
            for line in f:
                e=json.loads(line)
                if e['case']!='saved_prefix8190_boundary':continue
                reused_costs['requests' if e['event']=='request' else 'responses']+=1
                if e['event']=='response':
                    meta=e['response']['meta_info'];old_ids[e['arm']].extend(int(r[1]) for r in meta['output_token_logprobs'])
                    reused_costs['known_input_tokens']+=meta['prompt_tokens'];reused_costs['known_output_tokens']+=meta['completion_tokens']
        for arm,r in selected.items():
            records.append(dict(prefix_key=reused_key,arm=arm,reused=True,new_tokens=r['new_tokens'],
                charged_tokens=r['charged_tokens'],audit=r['audit'],stages=r['stages'],
                **action_status(old_ids[arm],tokenizer)))
        assert len(records)==24 and len({(r['prefix_key'],r['arm']) for r in records})==24
        paired=[]
        for fixture in fixtures:
            a={r['arm']:r for r in records if r['prefix_key']==fixture['key']}
            c,b=a['length_thought_native'],a['split_length_code_control']
            paired.append(dict(prefix_key=fixture['key'],original_exhausted=fixture['original_exhausted'],
                candidate_valid_action=c['valid_action_parsed'],control_valid_action=b['valid_action_parsed'],
                candidate_natural_role_stop=c['natural_role_stop'],control_natural_role_stop=b['natural_role_stop'],
                candidate_tokens=c['new_tokens'],control_tokens=b['new_tokens'],
                candidate_long_native_observed=any(s['phase']=='long_thought' for s in c['stages'])))
        release(claim['token']);released=claim['token'];claim=None
        assert not any(r['token']==released for r in snapshot()['reservations'])
        result=dict(at=datetime.now(timezone.utc).isoformat(),complete=True,registered_prefixes=12,
            distinct_original_tasks=4,paired=paired,records=records,new_costs=costs,
            reused_once_costs=reused_costs,diagnostic_actor_released=True,task_gain_proven=False,
            formal_task_calls=0,environment_calls=0,
            scope='All12 fixed prefix population,24 paths. One previously observed pair reused once; '
                  '11 new pairs registered after seeing that pair. Development diagnostic, correlated '
                  'within4 tasks, no task accuracy or independent confirmation. No continuation chosen '
                  'to resume an original task; natural termination/parseability are not semantic success.')
        save(DEST,'result.json',result)
        save(DEST,'state.json',dict(at=result['at'],phase='terminal',new_costs=costs,completed_paths=24))
        print(json.dumps({k:v for k,v in result.items() if k not in ['records','paired']}),flush=True)
    except BaseException as error:
        save(DEST,'state.json',dict(at=datetime.now(timezone.utc).isoformat(),phase='error',
            error=repr(error),new_costs=costs,completed_new_paths=len(records)))
        raise
    finally:
        if claim:release(claim['token'])


if __name__=='__main__':asyncio.run(main())
