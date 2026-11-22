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
DEST=ROOT/'artifacts/same_prefix_sampling_round291_20261018'
MANIFEST=ROOT/'artifacts/tb21_manifest_qwen35_two_methods_seven_hosts_round285_20261018.json'
HOSTS=[f'http://109.22.128.{n}:18600' for n in [162,148,147,157,161,144,150]]+['http://127.0.0.1:18610']
ARMS=['recovery_untruncated','early_switch_2048','native_thought_code_action']
THINK_END=248069


def utc():return datetime.now(timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text())
def save(p,d):
    tmp=Path(str(p)+'.tmp');tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
def rows(p):
    with p.open() as f:
        for l in f:yield json.loads(l)


def jobs_for(cases):
    # Put the two long boundary jobs first; shorter reply-start jobs backfill around them.
    return [(c,arm) for c in sorted(cases,key=lambda c:c['kind']!='boundary8192') for arm in ARMS
            if c['kind']=='reply_start' or arm=='recovery_untruncated']


def prepare():
    assert not (DEST/'protocol.json').exists(),'Preserve the registered diagnostic'
    DEST.mkdir(parents=True,exist_ok=True)
    old=ROOT/'artifacts/same_prefix_sampling_round287_20261018'
    cases=read(old/'fixtures.json');jobs=jobs_for(cases)
    assert len(jobs)==14 and len({(c['case'],a) for c,a in jobs})==14
    save(DEST/'fixtures.json',cases)
    save(DEST/'protocol.json',dict(at=utc(),arms=ARMS,hosts=HOSTS,repetitions=8,total_continuations=112,
        max_diagnostic_workers_per_host=6,total_actor_cap_per_host=8,max_new_tokens=16384,
        parameters=dict(recovery_untruncated=[1.,1.,-1,1.5],early_switch_2048='Code until 2048 thought tokens; native thereafter; Code for actions',
            native_thought_code_action='Native thinking from reply start; Code for naturally reached actions'),
        old_controls=str(old/'analysis.json'),new_native_or_fixed_code_runs=0,
        fixed_contexts_equal_old=True,all_results_retained=True,extra_online_critic_calls=0,hidden_feedback_to_actor=False,
        scope='Conditional sampling mechanism tests. Old same-prefix controls reused. Boundary contexts only get the new untruncated recovery arm; other two arms would duplicate the old long-switch boundary policy. No full-task score or best-of-N selection.',
        questions=['Does top-k/top-p truncation in recovery prevent repair?', 'Does earlier native thinking reduce loops without losing artifact correctness?']))
    (DEST/'source.py').write_bytes(Path(__file__).read_bytes())
    print('Frozen 112 continuations, up to 48 workers, no repeated controls.')


async def generate(client,case,arm,target):
    generated=[];stages=[];cost=dict(requests=0,responses=0,input_tokens=0,output_tokens=0)
    role=case['payload']['sampling_params']['stop_token_ids']
    role=[x for x in role if x!=THINK_END]
    prior=case['prior_reply_ids'];cap=16384;started=time.monotonic()
    while len(generated)<cap:
        current=prior+generated;thinking=THINK_END not in current
        split=arm!='recovery_untruncated'
        boundary=2048 if arm=='early_switch_2048' else 0
        short=thinking and len(current)<boundary
        params=dict(native=(1.,1.,-1,0.),fixed_code=(.6,.95,20,0.),recovery_untruncated=(1.,1.,-1,1.5))
        profile=('fixed_code' if not thinking or short else 'native') if split else arm
        temperature,top_p,top_k,presence=params[profile]
        requested=cap-len(generated)
        if split and short:requested=min(requested,boundary-len(current))
        stops=role+([THINK_END] if split and thinking else [])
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
            if not split:break
            if thinking and ids[-1]==THINK_END:continue
            if short and len(ids)==requested:continue
            break
        except Exception as error:
            return dict(complete=False,error=repr(error),cost=cost,stages=stages,elapsed=time.monotonic()-started)
    return dict(complete=True,completion_token_ids=generated,cost=cost,stages=stages,
        natural_thought_close=THINK_END in generated,role_stop=any(x in role for x in generated),
        diagnostic_cap_reached=len(generated)>=cap,elapsed=time.monotonic()-started)


async def worker(index,slot,host,queue):
    claim=None
    while claim is None:
        claim=acquire(host+'/v1',1,f'same-prefix-round291-{index}-{slot}','same-prefix-diagnostic')
        if claim is None:await asyncio.sleep(10)
    try:
        async with httpx.AsyncClient(base_url=host,trust_env=False,timeout=900.) as client:
            while not queue.empty():
                case,arm=queue.get_nowait()
                target=DEST/'runs'/case['case']/arm/str(index);target.mkdir(parents=True,exist_ok=True)
                assert not (target/'admitted.json').exists(),'Never repeat an admitted continuation'
                save(target/'admitted.json',dict(at=utc(),host=host,arm=arm,case=case['case'],repetition=index,worker=slot,pid=os.getpid()))
                result=await generate(client,case,arm,target)
                save(target/'result.json',dict(at=utc(),host=host,arm=arm,case=case['case'],repetition=index,**result))
                print(json.dumps(dict(at=utc(),host=index,worker=slot,case=case['case'],arm=arm,complete=result['complete'],cost=result['cost'])),flush=True)
                queue.task_done()
    finally:release(claim['token'])


async def run():
    assert (DEST/'source.py').read_bytes()==Path(__file__).read_bytes(),'Run frozen code'
    save(DEST/'running.json',dict(at=utc(),pid=os.getpid()))
    async with httpx.AsyncClient(trust_env=False,timeout=15.) as client:
        async def qualify(host,index):
            response=await client.get(host+'/get_server_info');response.raise_for_status();d=response.json()
            assert 'Qwen3.5-35B-A3B' in d['model_path'] and d.get('tp_size')==8
            save(DEST/f'endpoint{index}.json',d)
        await asyncio.gather(*(qualify(h,i) for i,h in enumerate(HOSTS)))
    futures=[]
    for index,host in enumerate(HOSTS):
        queue=asyncio.Queue()
        for job in jobs_for(read(DEST/'fixtures.json')):queue.put_nowait(job)
        futures.extend(worker(index,slot,host,queue) for slot in range(6))
    results=await asyncio.gather(*futures,return_exceptions=True)
    save(DEST/'terminal.json',dict(at=utc(),errors=[repr(r) for r in results if isinstance(r,Exception)]))


if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('action',choices=['prepare','run']);args=arg.parse_args()
    if args.action=='prepare':prepare()
    else:asyncio.run(run())
