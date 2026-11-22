"""Inventory actual task long-thought interventions, including pending usage."""
from datetime import datetime,timezone
import json
from pathlib import Path

ART=Path('/cpfs01/pnx/power_agent/artifacts')
TAG='qwen35_length_thought_screen_round255_20261017'


def rows(path):
    if path.exists():
        with path.open() as stream:
            for line in stream:
                if line.endswith('\n'):yield json.loads(line)


def main():
    manifest=json.loads((ART/f'tb21_manifest_{TAG}.json').read_text());records=[]
    for row in manifest['rows']:
        if row['arm']!='length_thought_native':continue
        directory=Path(row['outcome']).parent
        requests=list(rows(directory/'phase_recipe_requests_round190.jsonl'))
        if not requests:continue
        selected=[r for r in requests if r['payload']['sampling_params']['top_k']==-1]
        responses={r['serial']:r for r in rows(directory/'physical-rpc.jsonl')} if selected else {}
        interventions=[]
        for request in selected:
            group=[r for r in requests if r['reply_serial']==request['reply_serial']]
            prior=request['reply_prefix_ids'];generated=[]
            for earlier in group:
                if earlier['serial']>=request['serial']:break
                response=responses.get(earlier['serial'])
                if response:generated.extend(int(t[1]) for t in response['usage']['output_token_logprobs'])
            before=list(prior)+generated
            response=responses.get(request['serial'])
            ids=[int(t[1]) for t in response['usage']['output_token_logprobs']] if response else []
            params=request['payload']['sampling_params']
            consistent=(len(before)>=8192 and 248069 not in before
                and request['payload']['input_ids']==group[0]['payload']['input_ids']+generated
                and all(params[k]==v for k,v in dict(temperature=1.,presence_penalty=0.,top_p=1.,top_k=-1).items()))
            later=[r for r in group if r['serial']>request['serial']]
            interventions.append(dict(reply_serial=request['reply_serial'],request_serial=request['serial'],
                prefix_reply_tokens=len(before),prefix_and_mode_consistent=consistent,
                physical_return_present=response is not None,known_returned_tokens=len(ids),
                natural_thought_close_returned=bool(ids and ids[-1]==248069),
                later_code_action_returned=bool(later and later[0]['serial'] in responses
                    and later[0]['payload']['sampling_params']['top_k']==20)))
        p=Path(row['outcome']);outcome=json.loads(p.read_text()) if p.exists() else {}
        records.append(dict(task=row['task'],phase=outcome.get('phase'),raw_reward=outcome.get('raw_reward'),
            serialized_stage_requests=len(requests),interventions=interventions))
    all_interventions=[i for r in records for i in r['interventions']]
    result=dict(at=datetime.now(timezone.utc).isoformat(),started_primary_paths=len(records),
        actual_long_native_requests=len(all_interventions),returned_long_native_requests=sum(i['physical_return_present'] for i in all_interventions),
        pending_long_native_requests=sum(not i['physical_return_present'] for i in all_interventions),
        all_observed_prefix_modes_consistent=all(i['prefix_and_mode_consistent'] for i in all_interventions),
        records=records,task_gain_proven=False,
        scope='Actual serialized/returned task interventions only; pending final usage stays unknown. '
              'This is not a whole-trial audit or causal task-gain claim; no new model/environment calls.')
    (ART/'length_thought_actual_interventions_round258_20261017.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':main()
