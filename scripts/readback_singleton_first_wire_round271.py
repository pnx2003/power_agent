"""First physical replies/resources of the prospective length-thought screen."""
from datetime import datetime,timezone
import json
import math
from pathlib import Path
import tomllib

from power_agent.code_recipe_sampling_round157 import retained_mass
from scripts.audit_singleton_length_round267 import audit_reply

ART=Path('/cpfs01/pnx/power_agent/artifacts')
TAG='qwen35_singleton_length_screen_round269_20261017'


def rows(path):
    if path.exists():
        with path.open() as stream:
            for line in stream:
                if line.endswith('\n'):yield json.loads(line)


def main(both_endpoints=False):
    manifest=json.loads((ART/f'tb21_manifest_{TAG}.json').read_text())
    selected=manifest['rows'][:8] if both_endpoints else [r for r in manifest['rows'] if '109.22.128.148' in r['endpoint']][:4]
    checks=[]
    for row in selected:
        directory=Path(row['outcome']).parent;config=json.loads(Path(row['configuration']).read_text())
        task=tomllib.loads((Path(config['task']['path'])/'task.toml').read_text())
        expected=[task['environment']['memory_mb']*1024**2,int(task['environment']['cpus']*1e9)]
        resources=list(rows(directory/'resource-readback.jsonl'))
        resource_ok=len({x['container'] for x in resources})>=3 and all(x['actual']==expected and x['expected']==expected and x['passed'] for x in resources)
        samples=[e for e in rows(directory/'agent/cumulative_mcmc_events.jsonl') if e.get('event')=='sample']
        responses={r['serial']:r for r in rows(directory/'physical-rpc.jsonl')}
        requests=list(rows(directory/'native_public_progress_requests_round225.jsonl'))
        result=dict(task=row['task'],arm=row['arm'],endpoint=row['endpoint'],resources_match_original=resource_ok,
                    first_reply_ready=False)
        if samples and responses and requests:
            sample=samples[0]
            if row['arm'] in ['singleton_length_thought_native','chunk_length_thought_control']:
                phase=list(rows(directory/'phase_recipe_requests_round190.jsonl'))
                group=[r for r in phase if r['reply_serial']==phase[0]['reply_serial']] if phase else []
                wire=[dict(payload=r['payload'],response=dict(meta_info=responses[r['serial']]['usage']))
                      for r in group if r['serial'] in responses]
                check=audit_reply(wire,sample,action_code=row['arm']=='singleton_length_thought_native') if wire and len(wire)==len(group) else dict(consistent=False)
                result.update(first_reply_ready=check['consistent'],first_physical_requests=len(group),
                    first_reply_tokens=len(sample['completion_token_ids']),first_density_audit=check,
                    first_native_thought_requests=sum(w['payload']['sampling_params']['top_k']==-1 for w in wire))
            else:
                request=requests[0];response=responses.get(request['serial']);params=request['payload']['sampling_params']
                native=row['arm']=='native_stats'
                correct=all(params[k]==v for k,v in dict(temperature=1. if native else .6,
                    presence_penalty=0.,top_p=1. if native else .95,top_k=-1 if native else 20,
                    max_new_tokens=80000,sampling_seed=None).items())
                if response:
                    raw=response['usage']['output_token_logprobs'];tops=response['usage']['output_top_logprobs']
                    density=[x[0]-math.log(1. if native else retained_mass(top)[0]) for x,top in zip(raw,tops)]
                    consistent=len(raw)==len(tops) and sample['completion_token_ids']==[x[1] for x in raw] and all(
                        len(sample[k])==len(density) and all(math.isclose(x,y,abs_tol=1e-10) for x,y in zip(sample[k],density))
                        for k in ['base_logprobs','proposal_logprobs'])
                    result.update(first_reply_ready=correct and consistent,first_physical_requests=1,
                        first_reply_tokens=len(raw),first_density_consistent=consistent)
        checks.append(result)
    result=dict(at=datetime.now(timezone.utc).isoformat(),ready=all(c['resources_match_original'] and c['first_reply_ready'] for c in checks),
        checks=checks,task_gain_proven=False,scope='First actual environment and returned reply only. Final grades, full trial audit and complete costs separate. Native stage zero means no support/length intervention in this first reply.')
    if result['ready']:
        name='singleton_length_first_both_wire_round271_20261017.json' if both_endpoints else 'singleton_length_first_remote_wire_round271_20261017.json'
        (ART/name).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':main()
