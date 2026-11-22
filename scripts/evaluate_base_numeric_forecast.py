"""Frozen numerical forecasts on the previously selected native base cohort."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone
import urllib.request

import numpy as np
from tokenizers import Tokenizer
from scripts.run_research_expanded_boundary import service

ROOT=Path('/cpfs01/pnx/power_agent')
PARENT=ROOT/'artifacts/base_critic_context_diagnostic_20261011'
DATA=ROOT/'artifacts/base_numeric_forecast_diagnostic_20261011'
QUEUE=DATA/'launch.json'


def numerical_prompt(prompt):
    old='Choose A for likely eventual success or B for likely failure. Output only A or B.'
    assert old in prompt
    prompt=prompt.replace(old,'Report your estimated probability that the original agent will '
        'eventually pass the complete task, averaged over its future temperature-1 samples '
        'and environment feedback. The current action need not finish the task. This is '
        'a forecast of the future outcome, not your confidence in whether a label is above '
        '50 percent. Output JSON with exactly one field p_success, a number between 0 and 1. '
        'Do not output a label, percentage, explanation or confidence in your prediction.')
    return prompt+'{"p_success":'


def worker(host,shard):
    records=json.loads((DATA/'requests.json').read_text())['records'][shard::2]
    model,directory=service(host);tokenizer=Tokenizer.from_file(str(Path(directory)/'tokenizer.json'))
    assert all(r['model']==model for r in records)
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    output=DATA/f'results_shard{shard}.json'
    report=json.loads(output.read_text()) if output.exists() else dict(host=host,model=model,
        started_at=datetime.now(timezone.utc).isoformat(),records=[],labels_sent_to_service=False)
    done={r['index'] for r in report['records']};pending=[r for r in records if r['index'] not in done]
    for start in range(0,len(pending),4):
        batch=pending[start:start+4]
        inputs=[tokenizer.encode(r['prompt'],add_special_tokens=False).ids for r in batch]
        payload=dict(input_ids=inputs,sampling_params=dict(max_new_tokens=32,
            temperature=0.,top_p=1.,top_k=-1,stop=['}'],sampling_seed=20261011))
        request=urllib.request.Request(f'http://109.22.128.{host}:18600/generate',
            data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
        try:
            with opener.open(request,timeout=180) as response:results=json.load(response)
        except Exception as error:
            report.update(status='request_error',error_type=type(error).__name__)
            output.write_text(json.dumps(report,indent=2)+'\n');raise
        for row,result in zip(batch,results):
            text=result['text'].strip();meta=result['meta_info']
            try:
                probability=json.loads('{"p_success":'+text.rstrip('}')+'}')['p_success']
                assert isinstance(probability,(float,int)) and 0<=probability<=1
            except (ValueError,AssertionError):probability=None
            report['records'].append(dict(index=row['index'],task=row['task'],
                probability=probability,raw_numeric_completion=text,
                finish_reason=meta.get('finish_reason'),
                **{key:meta.get(key,0) for key in ['prompt_tokens','completion_tokens','cached_tokens']}))
        report.update(status='running',updated_at=datetime.now(timezone.utc).isoformat())
        output.write_text(json.dumps(report,indent=2)+'\n')
    report.update(status='finished',finished_at=datetime.now(timezone.utc).isoformat())
    output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(host=host,scored=len(report['records']),invalid=sum(r['probability'] is None for r in report['records']))))


def summarize():
    labels={r['index']:r['reward'] for r in json.loads((PARENT/'offline_labels.json').read_text())['records']}
    numerical={r['index']:r for path in DATA.glob('results_shard*.json') for r in json.loads(path.read_text())['records']}
    parent={}
    for path in PARENT.glob('results_shard*.json'):
        for r in json.loads(path.read_text())['records']:parent.setdefault(r['index'],{})[r['mode']]=r
    indices=sorted(i for i,r in numerical.items() if r['probability'] is not None and len(parent.get(i,{}))==2)
    out=dict(at=datetime.now(timezone.utc).isoformat(),selected_tasks=len(labels),observed=len(numerical),
        invalid=sum(r['probability'] is None for r in numerical.values()),common_tasks=len(indices),
        labels_used_online=False,parameters_fit=False,benchmark_gain_claim=False,modes={},
        interpretation='Fixed historical base selection and native first-response context. '
            'Numerical forecast versus A/B normalized token probability; no calibrated-Q guarantee '
            'or same-prefix action-ranking inference. All historical labels remain offline.')
    if indices:
        reward=np.array([labels[i] for i in indices]);prob=np.array([numerical[i]['probability'] for i in indices])
        out['successes']=float(reward.sum());out['observed_success_fraction']=float(reward.mean())
        for mode in ['action_only','public_context','numeric_context']:
            rows=[numerical[i] if mode=='numeric_context' else parent[i][mode] for i in indices]
            values=np.array([r['probability'] for r in rows]);clipped=np.clip(values,1e-12,1-1e-12)
            out['modes'][mode]=dict(mean_probability=float(values.mean()),brier=float(((values-reward)**2).mean()),
                log_loss=float((-reward*np.log(clipped)-(1-reward)*np.log1p(-clipped)).mean()),
                usage={key:sum(r[key] for r in rows) for key in ['prompt_tokens','completion_tokens','cached_tokens']})
        differences=(prob-reward)**2-np.array([(parent[i]['public_context']['probability']-labels[i])**2 for i in indices])
        rng=np.random.default_rng(20261011);boot=differences[rng.integers(0,len(indices),(5000,len(indices)))].mean(axis=1)
        out.update(numeric_minus_context_brier=float(differences.mean()),task_bootstrap_95_interval=np.quantile(boot,[.025,.975]).tolist(),fixed_half_probability_brier=.25)
    (DATA/'summary.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))


def launch():
    if QUEUE.exists():print(json.dumps(dict(queue=str(QUEUE),status='already_recorded')));return
    DATA.mkdir(exist_ok=True)
    parent=json.loads((PARENT/'requests.json').read_text())['records']
    records=[dict(index=r['index'],model=r['model'],task=r['task'],prompt=numerical_prompt(r['prompts']['public_context'])) for r in parent]
    (DATA/'requests.json').write_text(json.dumps(dict(records=records,labels_in_prompts=False,
        selected_by_frozen_parent_cohort=True,max_new_tokens=32,forecast_temperature=0.),indent=2)+'\n')
    workers=[]
    for shard,host in enumerate([153,157]):
        log=ROOT/'logs'/f'base_numeric_forecast_remote{host}_20261011.log'
        with log.open('ab') as out:
            p=subprocess.Popen([sys.executable,'-m','scripts.evaluate_base_numeric_forecast','--host',str(host),'--shard',str(shard)],
                stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
        workers.append(dict(host=host,shard=shard,pid=p.pid,log=str(log)))
    QUEUE.write_text(json.dumps(dict(created_at=datetime.now(timezone.utc).isoformat(),tasks=len(records),
        new_agent_rollouts=0,additional_workers=2,workers=workers),indent=2)+'\n')
    print(json.dumps(dict(queue=str(QUEUE),tasks=len(records),workers=workers)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--host',type=int);p.add_argument('--shard',type=int);p.add_argument('--summarize',action='store_true');args=p.parse_args()
    if args.summarize:summarize()
    elif args.host is not None:worker(args.host,args.shard)
    else:launch()
