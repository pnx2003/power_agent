"""Frozen-context sampling diagnostics. Does not alter formal task results."""
import argparse
import asyncio
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
import httpx

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path[:0]=[str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
from scripts.shared_endpoint_actor_reservations import acquire,release
DEST=ROOT/'artifacts/same_prefix_sampling_round287_20261018'
MANIFEST=ROOT/'artifacts/tb21_manifest_qwen35_two_methods_seven_hosts_round285_20261018.json'
HOSTS=[f'http://109.22.128.{n}:18600' for n in [162,148,147,157,161,144,150]]+['http://127.0.0.1:18610']
ARMS=['native','fixed_code','long_switch','recovery_parameters']
THINK_END=248069


def utc():return datetime.now(timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text())
def save(p,d):
    tmp=Path(str(p)+'.tmp');tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
def rows(p):
    with p.open() as f:
        for l in f:yield json.loads(l)


def prepare():
    assert not (DEST/'protocol.json').exists(),'Already frozen; do not overwrite or repeat.'
    manifest=read(MANIFEST);cases=[]
    specs=[('native_screen_feedback_recipe','sqlite-db-truncate',12),
           ('native_screen_feedback_recipe','sqlite-db-truncate',20),
           ('length_thought_native','regex-log',3),('length_thought_native','regex-log',29)]
    for arm,task,reply in specs:
        row=next(r for r in manifest['rows'] if r['arm']==arm and r['task']==task)
        directory=Path(row['outcome']).parent
        file='native_screen_recipe_requests_round215.jsonl' if arm.startswith('native') else 'phase_recipe_requests_round190.jsonl'
        request=next(r for r in rows(directory/file) if (r['serial']==reply if arm.startswith('native') else r['reply_serial']==reply and not r.get('reply_prefix_ids')))
        cases.append(dict(case=f'{task}-reply{reply}',task=task,kind='reply_start',source_arm=arm,
            source_request_file=str(directory/file),source_serial=request['serial'],prior_reply_ids=[],payload=request['payload']))
    for task in ['distribution-search','custom-memory-heap-crash']:
        row=next(r for r in manifest['rows'] if r['arm']=='length_thought_native' and r['task']==task)
        directory=Path(row['outcome']).parent
        stage=next(e for e in rows(directory/'agent/cumulative_mcmc_events.jsonl')
            if e.get('event')=='length_thought_recipe_stage' and e['phase']=='long_thought')
        file=directory/'phase_recipe_requests_round190.jsonl'
        request=next(r for r in rows(file) if r['serial']==stage['recipe_generation'])
        prior=request['payload']['input_ids'][-8192:]
        assert THINK_END not in prior
        cases.append(dict(case=task+'-boundary8192',task=task,kind='boundary8192',source_arm='length_thought_native',
            source_request_file=str(file),source_serial=request['serial'],prior_reply_ids=prior,payload=request['payload']))
    save(DEST/'fixtures.json',cases)
    save(DEST/'protocol.json',dict(at=utc(),repetitions=8,hosts=HOSTS,arms=ARMS,cases=[c['case'] for c in cases],
        total_continuations=192,max_new_tokens=16384,model='Qwen3.5-35B-A3B',pid=os.getpid(),
        assignment='Each host supplies one repetition of every case and every arm. Rotate arm order by host; no seed selection.',
        parameters=dict(native=[1.,1.,-1,0.],fixed_code=[.6,.95,20,0.],recovery_parameters=[1.,.95,20,1.5],long_switch='Code before 8192 open thought, native thereafter, Code after natural thought close'),
        scope='Conditional next-reply diagnostics, not full task scores or best-of-N. Original exact token inputs; no grader feedback in prompts. Recovery parameters forced for parameter isolation, not a claim original error detector activates on every frozen context.',
        scoring='Exact original tests applied offline only to supported generated artifact candidates; non-artifact actions unassessed. Boundary cases assess natural closure and action validity, not task success.',
        accounting='All physical requests, including failed/truncated continuations retained. Diagnostic cap 16384 new tokens differs from formal 80000 reply cap. No reruns.',
        baseline='Formal comparisons remain original round90 and include old16; diagnostic new-native continuations are necessary same-prefix controls, not repeated full baseline tasks.'))
    # Preserve exact runnable source before the first request.
    (DEST/'source.py').write_bytes(Path(__file__).read_bytes())
    print('Frozen 6 contexts, 192 continuations, 8 hosts.')


async def generate(client,case,arm,target):
    generated=[];stages=[];cost=dict(requests=0,responses=0,input_tokens=0,output_tokens=0)
    role=case['payload']['sampling_params']['stop_token_ids']
    role=[x for x in role if x!=THINK_END]
    prior=case['prior_reply_ids'];cap=16384;started=time.monotonic()
    while len(generated)<cap:
        current=prior+generated;thinking=THINK_END not in current
        short=thinking and len(current)<8192
        params=dict(native=(1.,1.,-1,0.),fixed_code=(.6,.95,20,0.),recovery_parameters=(1.,.95,20,1.5))
        profile=('fixed_code' if not thinking or short else 'native') if arm=='long_switch' else arm
        temperature,top_p,top_k,presence=params[profile]
        requested=cap-len(generated)
        if arm=='long_switch' and short:requested=min(requested,8192-len(current))
        stops=role+([THINK_END] if arm=='long_switch' and thinking else [])
        payload=dict(case['payload']);payload.update(input_ids=case['payload']['input_ids']+generated,
            logprob_start_len=len(case['payload']['input_ids'])+len(generated)-1,top_logprobs_num=0)
        payload['sampling_params']=dict(payload['sampling_params'],max_new_tokens=requested,
            temperature=temperature,top_p=top_p,top_k=top_k,presence_penalty=presence,
            stop_token_ids=stops,sampling_seed=None)
        serial=len(stages)+1
        save(target/f'request{serial}.json',payload);cost['requests']+=1
        try:
            response=await client.post('/generate',json=payload)
            save(target/f'response{serial}.json',dict(status=response.status_code,body=response.json()))
            response.raise_for_status();data=response.json();meta=data['meta_info']
            ids=[int(r[1]) for r in meta['output_token_logprobs']]
            cost['responses']+=1;cost['input_tokens']+=meta['prompt_tokens'];cost['output_tokens']+=meta['completion_tokens']
            stages.append(dict(profile=profile,prefix_reply_tokens=len(current),requested_tokens=requested,
                returned_tokens=len(ids),finish_reason=meta.get('finish_reason')))
            generated.extend(ids)
            if not ids or any(x in role for x in ids):break
            if arm!='long_switch':break
            if thinking and ids[-1]==THINK_END:continue
            if short and len(ids)==requested:continue
            break
        except Exception as error:
            return dict(complete=False,error=repr(error),cost=cost,stages=stages,elapsed=time.monotonic()-started)
    return dict(complete=True,completion_token_ids=generated,cost=cost,stages=stages,
        natural_thought_close=THINK_END in generated,role_stop=any(x in role for x in generated),
        diagnostic_cap_reached=len(generated)>=cap,elapsed=time.monotonic()-started)


async def worker(index,host,cases):
    claim=None
    while claim is None:
        claim=acquire(host+'/v1',1,f'same-prefix-round287-{index}','same-prefix-diagnostic')
        if claim is None:await asyncio.sleep(15)
    try:
        async with httpx.AsyncClient(base_url=host,trust_env=False,timeout=900.) as client:
            info=(await client.get('/get_server_info')).json()
            save(DEST/f'endpoint{index}.json',info)
            assert 'Qwen3.5-35B-A3B' in info['model_path']
            assert info.get('tp_size',info.get('tensor_parallel_size'))==8
            for case in cases:
                order=ARMS[index%4:]+ARMS[:index%4]
                for arm in order:
                    target=DEST/'runs'/case['case']/arm/str(index);target.mkdir(parents=True,exist_ok=True)
                    assert not (target/'admitted.json').exists(),'Never repeat an admitted continuation'
                    save(target/'admitted.json',dict(at=utc(),host=host,arm=arm,case=case['case'],repetition=index,pid=os.getpid()))
                    result=await generate(client,case,arm,target)
                    save(target/'result.json',dict(at=utc(),host=host,arm=arm,case=case['case'],repetition=index,**result))
                    print(json.dumps(dict(at=utc(),host=index,case=case['case'],arm=arm,complete=result['complete'],cost=result['cost'])),flush=True)
    finally:release(claim['token'])


async def run():
    assert (DEST/'source.py').read_bytes()==Path(__file__).read_bytes(),'Run frozen code'
    save(DEST/'running.json',dict(pid=os.getpid(),at=utc()))
    results=await asyncio.gather(*(worker(i,h,read(DEST/'fixtures.json')) for i,h in enumerate(HOSTS)),return_exceptions=True)
    save(DEST/'terminal.json',dict(at=utc(),errors=[repr(r) for r in results if isinstance(r,Exception)]))


if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('action',choices=['prepare','run']);args=arg.parse_args()
    if args.action=='prepare':prepare()
    else:asyncio.run(run())
