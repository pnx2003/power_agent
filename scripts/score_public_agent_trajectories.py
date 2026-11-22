"""Offline likelihood diagnostic on public trajectories; never feeds eval labels to agents.

Scores the first <=256 textual reasoning/content tokens using an explicit text
diagnostic template. This is NOT a reconstruction of the original behavior policy,
nor a full-trajectory density ratio or an off-policy importance weight.
"""
import argparse
import json
import random
import time
import urllib.request
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'artifacts/public_tmax_sampling_20261011'


def text_content(m):
    content=m.get('content') or ''
    return content if isinstance(content,str) else json.dumps(content,ensure_ascii=False)


def auc(rows, field):
    positives=[r[field] for r in rows if r['reward']==1]
    negatives=[r[field] for r in rows if r['reward']==0]
    return float(np.mean([float(a>b)+.5*float(a==b) for a in positives for b in negatives]))


def main(host, shard, paired=False):
    tok=Tokenizer.from_file('/cpfs01/pnx/models/Qwen/Qwen3.6-35B-A3B/tokenizer.json')
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    summary=json.loads((DATA/'summary.json').read_text())
    candidates=[]; rng=random.Random(20261011)
    for model in ('Qwen3.5-9B','tmax-9b'):
        if paired:
            tasks={}
            for r in summary['trajectories']:
                if r['model']==model and r['reward'] in (0,1):
                    tasks.setdefault(r['task'],{0:[],1:[]})[r['reward']].append(r)
            eligible=sorted(t for t,rs in tasks.items() if rs[0] and rs[1])
            for task in rng.sample(eligible,min(20,len(eligible))):
                candidates.extend(rng.choice(tasks[task][reward]) for reward in (0,1))
        else:
            for reward in (0,1):
                candidates += [r for r in summary['trajectories'] if r['model']==model and r['reward']==reward][:20]
    requests=[]
    for r in candidates[shard::2]:
        requests.append(dict(kind='public_evaluation',source=r['source'],model=r['model'],task=r['task'],reward=r['reward'],
            messages=json.loads(Path(r['source']).read_text())))
    data=json.loads((DATA/'training_rows_32.json').read_text())
    for row in ([] if paired else data['rows'][shard::2]):
        requests.append(dict(kind='public_sft',source_index=row['row_idx'],model='public_teacher',
            reward=None,messages=row['row']['messages']))
    outputs=[];output=DATA/f'native_{"paired_" if paired else ""}likelihood_shard{shard}.json'
    for i,record in enumerate(requests):
        messages=record.pop('messages')
        first=next(j for j,m in enumerate(messages) if m['role']=='assistant')
        history='\n\n'.join(m['role']+': '+text_content(m) for m in messages[:first])[-18000:]
        assistant=messages[first]
        reasoning=assistant.get('reasoning_content')
        if not reasoning:
            reasoning=(assistant.get('provider_specific_fields') or {}).get('reasoning_content')
        continuation=(reasoning+'\n' if reasoning else '')+text_content(assistant)
        if not continuation:
            continuation=json.dumps(assistant.get('tool_calls') or [])
        prefix=tok.encode('<|im_start|>user\nContinue the assistant interaction. Context:\n'+history+
            '\n<|im_end|>\n<|im_start|>assistant\n<think>\n',add_special_tokens=False).ids
        tokens=tok.encode(continuation,add_special_tokens=False).ids[:256]
        req=urllib.request.Request(f'http://109.22.128.{host}:18600/generate',
            data=json.dumps(dict(input_ids=prefix+tokens,sampling_params=dict(max_new_tokens=1,
                temperature=1.,top_p=1.,top_k=-1),return_logprob=True,
                logprob_start_len=len(prefix)-1)).encode(),headers={'Content-Type':'application/json'})
        started=time.monotonic()
        with opener.open(req,timeout=240) as response: result=json.load(response)
        rows=result['meta_info']['input_token_logprobs'][-len(tokens):]
        assert [r[1] for r in rows]==tokens
        logps=[r[0] for r in rows]
        outputs.append(dict(record,scored_tokens=len(tokens),mean_logp=float(np.mean(logps)),
            sum_logp=float(np.sum(logps)),prompt_tokens=len(prefix),elapsed_sec=time.monotonic()-started))
        output.write_text(json.dumps(dict(host=host,shard=shard,records=outputs,
            scope='Diagnostic text template, first <=256 tokens; not logged behavior density or causal RL evaluation.'),indent=2)+'\n')
        print(json.dumps(dict(host=host,completed=i+1,total=len(requests),kind=record['kind'],mean_logp=outputs[-1]['mean_logp'])),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--host',type=int,required=True);p.add_argument('--shard',type=int,required=True);p.add_argument('--paired',action='store_true')
    a=p.parse_args();main(a.host,a.shard,a.paired)
