"""Finalize finite mechanism tests and account for actual worker occupancy."""
from collections import defaultdict
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path('/cpfs01/pnx/power_agent');D=ROOT/'artifacts/same_prefix_sampling_round291_20261018'
PY='/cpfs01/pnx/miniconda3/envs/tb2.1/bin/python'


def read(p):return json.loads(p.read_text())
def main():
    while not (D/'terminal.json').exists():time.sleep(15)
    for python,script in [(PY,'evaluate_same_prefix_round291.py'),(sys.executable,'replay_distribution_boundary_round291.py')]:
        with (D/(script+'.log')).open('ab') as log:
            done=subprocess.run([python,str(ROOT/'scripts'/script)],cwd=ROOT,stdout=log,stderr=log)
        if done.returncode:raise RuntimeError('Offline check failed: '+script)
    analysis=read(D/'analysis.json');old=read(ROOT/'artifacts/same_prefix_sampling_round287_20261018/analysis.json')
    fixtures={c['case']:c for c in read(D/'fixtures.json')};costs={};checked=0;occupancy=defaultdict(list);totals=defaultdict(lambda:dict(continuations=0,output_tokens=0))
    for file in D.glob('runs/*/*/*/result.json'):
        result=read(file);case=fixtures[result['case']];prior=[];totals[result['host']]['continuations']+=1;totals[result['host']]['output_tokens']+=result['cost']['output_tokens']
        for i,stage in enumerate(result['stages'],1):
            q=file.parent/f'request{i}.json';p=file.parent/f'response{i}.json';payload=read(q);response=read(p)['body'];ids=[int(x[1]) for x in response['meta_info']['output_token_logprobs']]
            assert payload['input_ids']==case['payload']['input_ids']+prior
            assert len(ids)==stage['returned_tokens']==response['meta_info']['completion_tokens']
            expected={'native':(1.,1.,-1,0.),'fixed_code':(.6,.95,20,0.),'recovery_untruncated':(1.,1.,-1,1.5)}[stage['profile']]
            assert tuple(payload['sampling_params'][k] for k in ['temperature','top_p','top_k','presence_penalty'])==expected
            occupancy[result['host']].extend([(q.stat().st_mtime,1),(p.stat().st_mtime,-1)]);prior.extend(ids);checked+=1
        assert prior==result.get('completion_token_ids',prior)
        assert len(prior)==result['cost']['output_tokens'] and len(prior)<=16384
    for host,events in occupancy.items():
        active=peak=0
        for _,change in sorted(events):active+=change;peak=max(peak,active)
        totals[host]['peak_outstanding_http_requests_from_file_times']=peak
    for arm in ['recovery_untruncated','early_switch_2048','native_thought_code_action']:
        candidate=[r for r in analysis['records'] if r['arm']==arm];keys={(r['case'],r['repetition']) for r in candidate}
        native=[r for r in old['records'] if r['arm']=='native' and (r['case'],r['repetition']) in keys]
        sums={label:{k:sum(r['cost'][k] for r in rows) for k in ['requests','responses','input_tokens','output_tokens']} for label,rows in [('candidate',candidate),('reused_native',native)]}
        costs[arm]=dict(continuations=len(candidate),reused_native_controls=len(native),totals=sums,
            ratios={k:sums['candidate'][k]/sums['reused_native'][k] for k in ['requests','input_tokens','output_tokens']})
    result=dict(at=datetime.now(timezone.utc).isoformat(),completed=analysis['completed'],planned=112,
        all_physical_stages_checked=checked,exact_prompts_and_preserved_tokens_verified=True,
        endpoint_work=dict(totals),costs=costs,artifact_results=analysis['groups'],
        distribution_replay=read(D/'distribution_replay_summary.json')['by_arm'],
        scope='Finite conditional sampling tests, eight same-host repetitions, reused native controls, no score-based candidate selection or new full-task scores. Peak HTTP occupancy is not GPU utilization percentage. Input includes cache.',
        next_work_requires_evidence='Judge actual artifact correctness and conditional costs; do not expand full-task policies solely to occupy GPUs.')
    (D/'findings.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(completed=result['completed'],costs=costs,endpoint_work=dict(totals))))


if __name__=='__main__':main()
