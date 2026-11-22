"""Fixed offline critic diagnostic on native historical base first actions.

One trial per task is selected by configuration resemblance then fixed path,
before consulting success labels. Two frozen critic prompts are compared by
proper scoring loss. This does not estimate same-prefix action ranking or
current-policy MH gain, and no result is exported to an actor.
"""
import argparse
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import os
from datetime import datetime, timezone
import urllib.request

import numpy as np
from tokenizers import Tokenizer
from harbor.agents.terminus_2.terminus_2 import Command
from research.sampling.power_sampling import SGLangPowerSamplingLLM
from power_agent.action_boundary_value_mh import action_value_prompt
from power_agent.context_delayed_action_mh import continuation_value_prompt
from power_agent.value_guided_experience_mh import normalized_success_score
from scripts.run_research_expanded_boundary import service

ROOT=Path('/cpfs01/pnx/power_agent')
DATA=ROOT/'artifacts/base_critic_context_diagnostic_20261011'
QUEUE=DATA/'launch.json'


def prepare():
    DATA.mkdir(exist_ok=True)
    source=json.loads((ROOT/'artifacts/existing_base_prefix_cohorts_20261011.json').read_text())
    groups={}
    for row in source['rows']:
        if row['prefix_kind']=='native_token_ids':groups.setdefault((row['model'],row['task']),[]).append(row)
    tokenizer=Tokenizer.from_file('/cpfs01/pnx/models/Qwen/Qwen3.6-35B-A3B/tokenizer.json')
    requests=[];labels=[]
    for (model,task),rows in sorted(groups.items()):
        def rank(row):
            kw=row['profile']['actor'].get('kwargs',{})
            return (kw.get('llm_kwargs',{}).get('max_tokens')!=80000,
                kw.get('temperature')!=1,row['config'],row['result'])
        row=min(rows,key=rank)
        raw=tokenizer.decode(row['initial_prefix'],skip_special_tokens=False)
        messages=[dict(role=m.group(1),content=m.group(2)) for m in re.finditer(
            r'<\|im_start\|>(system|user|assistant)\n(.*?)<\|im_end\|>',raw,re.S)]
        assert messages and messages[-1]['role']=='user'
        first=next(s for s in json.loads(Path(row['trajectory']).read_text())['steps'] if s['source']=='agent')
        raw_response=tokenizer.decode(first['metrics']['completion_token_ids'],skip_special_tokens=False)
        content,reasoning=SGLangPowerSamplingLLM._split_reasoning(raw_response)
        assistant=dict(role='assistant',content=content)
        commands=[Command(c['keystrokes'],c['duration']) for c in row['commands']]
        instruction=(Path('/cpfs01/pnx/terminal-bench-2-1/tasks')/task/'instruction.md').read_text()
        assert instruction.strip() in row['initial_public_message']
        kw=row['profile']['actor'].get('kwargs',{})
        resources=dict(historical_reply_cap=kw.get('llm_kwargs',{}).get('max_tokens'),
            historical_whole_returned_cap=kw.get('total_token_limit'),
            historical_agent_timeout_override=row['profile']['actor'].get('override_timeout_sec'),
            historical_timeout_multiplier=row['profile']['timeout_multiplier'])
        prompt=messages[-1]['content'];history=messages[:-1]
        prompts=dict(action_only=action_value_prompt(instruction,'',[],commands,False,
                resources,dict(model=model,temperature=kw.get('temperature'),experience_in_actor_prompt=False,MH=False)),
            public_context=continuation_value_prompt(instruction,history,prompt,assistant,
                commands,False,resources,model))
        index=len(requests)
        requests.append(dict(index=index,task=task,model=model,prompts=prompts,
            source_trajectory=row['trajectory'],source_result=row['result'],
            source_config=row['config'],behavior_profile=row['profile']))
        labels.append(dict(index=index,task=task,reward=row['reward']))
    (DATA/'requests.json').write_text(json.dumps(dict(records=requests,
        selected_without_reward=True,labels_in_prompts=False,hyperparameters_fit=False),indent=2)+'\n')
    (DATA/'offline_labels.json').write_text(json.dumps(dict(records=labels,exported_online=False),indent=2)+'\n')
    return requests


def run_worker(host,shard):
    rows=json.loads((DATA/'requests.json').read_text())['records'][shard::2]
    model,directory=service(host)
    assert all(row['model']==model for row in rows)
    tokenizer=Tokenizer.from_file(str(Path(directory)/'tokenizer.json'))
    choices=[tokenizer.encode(c,add_special_tokens=False).ids for c in 'AB']
    assert all(len(c)==1 for c in choices)
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    output=DATA/f'results_shard{shard}.json'
    report=json.loads(output.read_text()) if output.exists() else dict(host=host,model=model,
        started_at=datetime.now(timezone.utc).isoformat(),records=[],labels_sent_to_service=False)
    done={(r['index'],r['mode']) for r in report['records']}
    pending=[(r,mode) for r in rows for mode in ['action_only','public_context'] if (r['index'],mode) not in done]
    for start in range(0,len(pending),4):
        batch=pending[start:start+4]
        prefixes=[tokenizer.encode(row['prompts'][mode],add_special_tokens=False).ids for row,mode in batch]
        inputs=[prefix+choice for prefix in prefixes for choice in choices]
        starts=[len(prefix)-1 for prefix in prefixes for _ in choices]
        payload=dict(input_ids=inputs,logprob_start_len=starts,return_logprob=True,
            sampling_params=dict(max_new_tokens=1,temperature=1.,top_p=1.,top_k=-1,sampling_seed=20261011))
        request=urllib.request.Request(f'http://109.22.128.{host}:18600/generate',
            data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
        try:
            with opener.open(request,timeout=180) as response:results=json.load(response)
        except Exception as error:
            report.update(status='request_error',error_type=type(error).__name__)
            output.write_text(json.dumps(report,indent=2)+'\n');raise
        for i,(row,mode) in enumerate(batch):
            pair=results[2*i:2*i+2];scores=[]
            for j,r in enumerate(pair):
                score=r['meta_info']['input_token_logprobs'][-1]
                assert score[1]==choices[j][0];scores.append(score[0])
            usage={key:sum(r['meta_info'].get(key,0) for r in pair) for key in ['prompt_tokens','completion_tokens','cached_tokens']}
            report['records'].append(dict(index=row['index'],task=row['task'],mode=mode,
                probability=normalized_success_score(*scores),log_choice_probabilities=scores,**usage))
        report.update(status='running',updated_at=datetime.now(timezone.utc).isoformat())
        output.write_text(json.dumps(report,indent=2)+'\n')
    report.update(status='finished',finished_at=datetime.now(timezone.utc).isoformat())
    output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(host=host,scored=len(report['records']),status='finished')))


def summarize():
    labels={r['index']:r['reward'] for r in json.loads((DATA/'offline_labels.json').read_text())['records']}
    scores={}
    for path in DATA.glob('results_shard*.json'):
        for r in json.loads(path.read_text())['records']:scores.setdefault(r['index'],{})[r['mode']]=r
    paired=[(index,p) for index,p in scores.items() if len(p)==2]
    out=dict(at=datetime.now(timezone.utc).isoformat(),paired_tasks=len(paired),
        selected_tasks=len(labels),successes=sum(labels[index] for index,_ in paired),modes={},
        labels_used_online=False,parameters_fit=False,current_policy_gain_claim=False,
        interpretation='One historical native base per task, original historical budgets and nominal model. '
            'Proper-score diagnostic across states, not same-prefix action ranking or unbiased current-policy MH gain. '
            'No critic fitting or online export. Current deployed hyperparameters were frozen before this analysis.')
    if paired:
        for mode in ['action_only','public_context']:
            rows=[p[mode] for _,p in paired];prob=np.array([r['probability'] for r in rows]);reward=np.array([labels[i] for i,_ in paired])
            clipped=np.clip(prob,1e-12,1-1e-12)
            out['modes'][mode]=dict(mean_probability=float(prob.mean()),brier=float(np.mean((prob-reward)**2)),
                log_loss=float(np.mean(-reward*np.log(clipped)-(1-reward)*np.log1p(-clipped))),
                usage={key:sum(r[key] for r in rows) for key in ['prompt_tokens','completion_tokens','cached_tokens']})
        difference=np.array([(p['public_context']['probability']-labels[i])**2-(p['action_only']['probability']-labels[i])**2 for i,p in paired])
        rng=np.random.default_rng(20261011)
        bootstrap=difference[rng.integers(0,len(difference),(5000,len(difference)))].mean(axis=1)
        out.update(context_minus_action_brier=float(difference.mean()),
            task_bootstrap_95_interval=np.quantile(bootstrap,[.025,.975]).tolist(),
            fixed_half_probability_brier=.25)
    (DATA/'summary.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))


def launch():
    if QUEUE.exists():print(json.dumps(dict(queue=str(QUEUE),status='already_recorded')));return
    rows=prepare();workers=[]
    for shard,host in enumerate([153,157]):
        log=ROOT/'logs'/f'base_critic_context_remote{host}_20261011.log'
        with log.open('ab') as out:
            p=subprocess.Popen([sys.executable,'-m','scripts.evaluate_base_critic_context','--host',str(host),'--shard',str(shard)],
                stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
        workers.append(dict(host=host,shard=shard,pid=p.pid,log=str(log)))
    QUEUE.write_text(json.dumps(dict(created_at=datetime.now(timezone.utc).isoformat(),
        tasks=len(rows),requests=2*len(rows),additional_workers=2,workers=workers,
        new_agent_rollouts=0,online_label_export=False),indent=2)+'\n')
    print(json.dumps(dict(queue=str(QUEUE),tasks=len(rows),workers=workers)))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--host',type=int);parser.add_argument('--shard',type=int)
    parser.add_argument('--summarize',action='store_true');args=parser.parse_args()
    if args.summarize:summarize()
    elif args.host is not None:run_worker(args.host,args.shard)
    else:launch()
