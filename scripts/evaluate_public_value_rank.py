"""Label-blind public-prefix critic diagnostic, queued after the development pilot.

All public evaluation tasks overlap TB2.1. Results are descriptive offline
evidence only: no fitting, hyperparameter selection or online experience export.
The public behavior policies also differ from the live Qwen3.6 policy.
"""
import argparse
import json
import math
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from tokenizers import Tokenizer

from power_agent.value_guided_experience_mh import value_prompt, normalized_success_score
from scripts.run_research_value_mh import MANIFEST
from scripts.run_tb21_v79_sampling import ROOT, alive

DATA = ROOT/'artifacts/public_tmax_sampling_20261011'


def public_turns(messages):
    commands = []; turns = []
    for message in messages:
        if message['role'] == 'assistant':
            commands = []
            for call in message.get('tool_calls') or []:
                function = call.get('function') or {}
                args = function.get('arguments') or '{}'
                args = json.loads(args) if isinstance(args,str) else args
                command = args.get('command')
                if command is not None:
                    commands.append(SimpleNamespace(keystrokes=str(command)))
        elif message['role'] == 'tool':
            content = message.get('content') or ''
            content = content if isinstance(content,str) else json.dumps(content)
            turns.append(SimpleNamespace(commands=list(commands), terminal_output=content,
                                         complete=False))
    return turns


def prepare(shard):
    previous = json.loads((DATA/f'native_paired_likelihood_shard{shard}.json').read_text())
    records = []
    for record in previous['records']:
        messages = json.loads(Path(record['source']).read_text())
        task = next(m['content'] for m in messages if m['role']=='user')
        turns = public_turns(messages)
        for stage in (1, 5, 10, 'last'):
            count = len(turns) if stage=='last' else min(stage,len(turns))
            prefix = turns[:count]
            records.append(dict(model=record['model'],task=record['task'],
                source=record['source'],reward=record['reward'],stage=stage,
                public_interactions=count,total_interactions=len(turns),
                short_trace=stage!='last' and len(turns)<stage,
                prompt=value_prompt(task,'',prefix)))
    output = DATA/f'public_value_requests_shard{shard}.json'
    output.write_text(json.dumps(dict(records=records,
        label_used_in_prompt=False,training_experience_in_prompt=False,
        scope='Public trajectory descriptions only. Labels stay offline and '
              'are not exported into live agent memories or critic parameters.'),indent=2)+'\n')
    return records


def wait_pilot_host(host):
    while True:
        manifest = json.loads(MANIFEST.read_text())
        cells = [c for c in manifest['cells'] if c['host']==host]
        if all(c['status'] in ('finished','trial_error','stopped_without_result')
               and not alive(c.get('pid')) for c in cells):
            return
        time.sleep(30)


def summarize(records):
    rng = np.random.default_rng(20261011); groups = {}
    for model in ('Qwen3.5-9B','tmax-9b'):
        for stage in (1,5,10,'last'):
            by_task = {}
            for row in records:
                if row['model']==model and row['stage']==stage:
                    by_task.setdefault(row['task'],{})[row['reward']] = row['public_value']
            pairs = [r for r in by_task.values() if 0 in r and 1 in r]
            if not pairs:
                continue
            gaps = np.array([p[1]-p[0] for p in pairs])
            wins = (gaps>0).astype(float)+.5*(gaps==0)
            weighted = np.sign(gaps)*(-np.expm1(-4*np.abs(gaps)))
            samples = weighted[rng.integers(0,len(pairs),(3000,len(pairs)))].mean(axis=1)
            groups[f'{model}:{stage}'] = dict(task_pairs=len(pairs),
                paired_success_score_win_fraction=float(wins.mean()),
                mean_weighted_rank_score=float(weighted.mean()),
                task_bootstrap_95_interval=np.quantile(samples,[.025,.975]).tolist())
    return dict(groups=groups,
        interpretation='The weighted score diagnoses ranking magnitudes. Public '
          'task pairs do not share one conditional prefix or the current behavior '
          'policy, so they do not estimate actual live independence-MH reward gain.',
        labels_used_online=False,parameters_fit=False,benchmark_gain_claim=False)


def main(host,shard,after_pilot=False,prepare_only=False):
    records = prepare(shard)
    if prepare_only:
        print(json.dumps(dict(shard=shard,prefixes=len(records)))); return
    if after_pilot:
        wait_pilot_host(host)
    tok = Tokenizer.from_file('/cpfs01/pnx/models/Qwen/Qwen3.6-35B-A3B/tokenizer.json')
    choices = [tok.encode(c,add_special_tokens=False).ids for c in 'AB']
    assert all(len(c)==1 for c in choices)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    output = DATA/f'public_value_results_shard{shard}.json'
    done = json.loads(output.read_text())['records'] if output.exists() else []
    for start in range(len(done),len(records),8):
        batch = records[start:start+8]
        prompts = [tok.encode(r['prompt'],add_special_tokens=False).ids for r in batch]
        inputs = [prefix+choice for prefix in prompts for choice in choices]
        starts = [len(prefix)-1 for prefix in prompts for _ in choices]
        req = urllib.request.Request(f'http://109.22.128.{host}:18600/generate',
            headers={'Content-Type':'application/json'},data=json.dumps(dict(input_ids=inputs,
                return_logprob=True,logprob_start_len=starts,sampling_params=dict(
                max_new_tokens=1,temperature=1.,top_p=1.,top_k=-1))).encode())
        started = time.monotonic()
        with opener.open(req,timeout=240) as response:
            scored = json.load(response)
        elapsed = time.monotonic()-started
        for i,record in enumerate(batch):
            scores = [scored[2*i+j]['meta_info']['input_token_logprobs'][-1][0]
                      for j in (0,1)]
            assert all(scored[2*i+j]['meta_info']['input_token_logprobs'][-1][1]
                       ==choices[j][0] for j in (0,1))
            usage = [scored[2*i+j]['meta_info'] for j in (0,1)]
            row = {k:v for k,v in record.items() if k!='prompt'}
            row.update(public_value=normalized_success_score(*scores),
                log_choice_probabilities=scores,batch_elapsed_sec=elapsed,
                prompt_tokens=sum(u['prompt_tokens'] for u in usage),
                output_tokens=sum(u['completion_tokens'] for u in usage),
                cache_tokens=sum(u.get('cached_tokens',0) for u in usage))
            done.append(row)
        output.write_text(json.dumps(dict(host=host,records=done,
            summary=summarize(done),prompt_source='value_prompt with empty training guide'),indent=2)+'\n')
        print(json.dumps(dict(host=host,prefixes_done=len(done),total=len(records))),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--host',required=True,type=int)
    parser.add_argument('--shard',required=True,type=int)
    parser.add_argument('--after-pilot',action='store_true')
    parser.add_argument('--prepare-only',action='store_true')
    args=parser.parse_args();main(args.host,args.shard,args.after_pilot,args.prepare_only)
