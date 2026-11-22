"""Small public training download and descriptive trajectory audit.

Do not interpret teacher SFT frequencies as the frozen agent's success probabilities.
Public evaluation outcomes are offline diagnostics only, never online guidance.
"""
import collections
import json
import time
import urllib.request
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/public_tmax_sampling_20261011'
CONFIG='skill_tax_20260505_2.2k_combined_balanced_thinking_all'
URL=f'https://datasets-server.huggingface.co/rows?dataset=allenai%2Ftmax-sft&config={CONFIG}&split=train&offset=0&length=32'


def main():
    OUT.mkdir(exist_ok=True); attempts=[];data=None
    for mode in ('no_proxy','environment_proxy'):
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}) if mode=='no_proxy' else urllib.request.ProxyHandler())
        started=time.monotonic()
        try:
            with opener.open(URL,timeout=22) as response: data=json.load(response)
            (OUT/'training_rows_32.json').write_text(json.dumps(data)+'\n')
            attempts.append(dict(mode=mode,status='downloaded',seconds=time.monotonic()-started,rows=len(data.get('rows',[]))))
            break
        except Exception as e:
            attempts.append(dict(mode=mode,status='failed',seconds=time.monotonic()-started,error=type(e).__name__))
    base=Path('/cpfs01/pnx/tmax/evaluation_assets/daytona')
    summaries=[]
    for model in ('Qwen3.5-9B','tmax-9b'):
        for path in sorted((base/model/'terminal-bench-2-0').glob('*/agent/trajectory.json')):
            messages=json.loads(path.read_text());result_path=path.parent.parent/'result.json'
            result=json.loads(result_path.read_text()) if result_path.exists() else {}
            verifier=result.get('verifier_result') or {}; rewards=verifier.get('rewards') or {}
            reward=rewards.get('reward');assistant=[m for m in messages if m.get('role')=='assistant']
            calls=[c for m in assistant for c in m.get('tool_calls',[])]
            serialized=[json.dumps(m,sort_keys=True,ensure_ascii=False) for m in assistant]
            summaries.append(dict(model=model,task=path.parent.parent.name.rsplit('__',1)[0],
                reward=reward,assistant_turns=len(assistant),tool_calls=len(calls),
                assistant_chars=sum(len(s) for s in serialized),
                repeated_assistant_turns=len(serialized)-len(set(serialized)),
                native_logprob_available=any('logprobs' in m for m in messages),source=str(path)))
    groups=[]
    for model in ('Qwen3.5-9B','tmax-9b'):
        for passed in (True,False):
            rows=[r for r in summaries if r['model']==model and r['reward'] is not None and (r['reward']==1)==passed]
            groups.append(dict(model=model,passed=passed,trials=len(rows),
                means={k:sum(r[k] for r in rows)/len(rows) if rows else None
                       for k in ('assistant_turns','tool_calls','assistant_chars','repeated_assistant_turns')}))
    output=dict(dataset='allenai/tmax-sft',config=CONFIG,download_attempts=attempts,
        download_url=URL,downloaded_rows=len(data.get('rows',[])) if data else 0,
        training_row_fields=list(data['rows'][0]['row']) if data and data.get('rows') else [],
        public_evaluation_trials=len(summaries),groups=groups,trajectories=summaries,
        limitations=['Teacher/SFT success-selected samples cannot calibrate base-policy future success.',
          'Evaluation traces are offline descriptive evidence; exclude these task outcomes from online proposals and value fitting.',
          'No logged behavior logprobs: cannot compute exact off-policy IS weights from trajectory text alone.',
          'Comparisons are observational across different models, not an RL causal ablation.'])
    (OUT/'summary.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps({k:v for k,v in output.items() if k not in ('trajectories',)}))


if __name__=='__main__':main()
