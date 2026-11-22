"""Audit the actual diagnostic transport, token preservation and costs."""
import json
from pathlib import Path
from datetime import datetime,timezone

D=Path('/cpfs01/pnx/power_agent/artifacts/same_prefix_sampling_round287_20261018')
def read(p):return json.loads(p.read_text())
def main():
    cases={c['case']:c for c in read(D/'fixtures.json')};checked=0;records=[]
    for path in D.glob('runs/*/*/*/result.json'):
        r=read(path);c=cases[r['case']];previous=[];input_tokens=0
        for i,stage in enumerate(r['stages'],1):
            q=read(path.parent/f'request{i}.json');data=read(path.parent/f'response{i}.json')['body'];meta=data['meta_info'];ids=[int(x[1]) for x in meta['output_token_logprobs']]
            assert q['input_ids']==c['payload']['input_ids']+previous
            assert len(ids)==meta['completion_tokens']==stage['returned_tokens']
            assert meta['prompt_tokens']==len(q['input_ids'])
            expected={'native':(1.,1.,-1,0.),'fixed_code':(.6,.95,20,0.),'recovery_parameters':(1.,.95,20,1.5)}[stage['profile']]
            assert tuple(q['sampling_params'][k] for k in ['temperature','top_p','top_k','presence_penalty'])==expected
            previous+=ids;input_tokens+=meta['prompt_tokens'];checked+=1
        assert previous==r.get('completion_token_ids',previous)
        assert sum(s['returned_tokens'] for s in r['stages'])==r['cost']['output_tokens']
        assert input_tokens==r['cost']['input_tokens']
        assert len(previous)<=16384
        records.append(r)
    result=dict(at=datetime.now(timezone.utc).isoformat(),continuations=len(records),planned=192,
        physical_stages_verified=checked,all_checked_consistent=True,
        all_results_retained=len(records)==192 and all((D/'runs'/c/a/str(i)/'result.json').exists() for c in cases for a in ['native','fixed_code','long_switch','recovery_parameters'] for i in range(8)),
        costs={k:sum(r['cost'][k] for r in records) for k in ['requests','responses','input_tokens','output_tokens']},
        complete_http_usage=all(r['cost']['requests']==r['cost']['responses'] for r in records),
        note='Input includes cached tokens. This verifies diagnostic parameters, exact saved prompts and retained generated tokens, not corrected proposal densities or task gains.')
    (D/'transport_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
if __name__=='__main__':main()
