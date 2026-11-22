"""Actual formal support/length interventions; pending usage stays unknown."""
from collections import defaultdict
from datetime import datetime,timezone
import json
from pathlib import Path

from scripts.audit_singleton_length_round267 import SupportReplay

ART=Path('/cpfs01/pnx/power_agent/artifacts')
TAG='qwen35_singleton_length_screen_round269_20261017'


def rows(path):
    if path.exists():
        with path.open() as stream:
            for line in stream:
                if line.endswith('\n'):yield json.loads(line)


def main():
    manifest=json.loads((ART/f'tb21_manifest_{TAG}.json').read_text());records=[]
    for row in manifest['rows']:
        if row['arm']!='singleton_length_thought_native':continue
        directory=Path(row['outcome']).parent
        requests=list(rows(directory/'phase_recipe_requests_round190.jsonl'))
        if not requests:continue
        interventions=[]
        if any(r['payload']['sampling_params']['top_k']==-1 for r in requests):
            responses={r['serial']:r for r in rows(directory/'physical-rpc.jsonl')}
            groups=defaultdict(list)
            for r in requests:groups[r['reply_serial']].append(r)
            replay=SupportReplay(True)
            for serial,group in groups.items():
                wire=[dict(payload=r['payload'],response=dict(meta_info=responses[r['serial']]['usage']))
                      for r in group if r['serial'] in responses]
                unknown=[r for r in group if r['serial'] not in responses]
                check=replay.audit_reply(wire,None,reply_prefix_ids=group[0]['reply_prefix_ids'],
                    pending_payload=unknown[0]['payload'] if len(unknown)==1 else None) if wire else dict(
                        errors=[dict(kind='no_returned_history')])
                errors=[e for e in check['errors'] if e['kind']!='unexplained_unpublished_reply']
                generated=[]
                for r in group:
                    response=responses.get(r['serial'])
                    ids=[int(t[1]) for t in response['usage']['output_token_logprobs']] if response else None
                    if r['payload']['sampling_params']['top_k']==-1:
                        before=group[0]['reply_prefix_ids']+generated
                        later=[x for x in group if x['serial']>r['serial']]
                        consistent=(not errors and 248069 not in before
                            and r['payload']['input_ids']==group[0]['payload']['input_ids']+generated)
                        interventions.append(dict(reply_serial=serial,request_serial=r['serial'],
                            prefix_reply_tokens=len(before),trigger_reason=check.get('trigger_reason'),
                            trigger_at_reply_tokens=check.get('trigger_at_reply_tokens'),
                            actual_profile_and_history_consistent=consistent,
                            physical_return_present=response is not None,
                            known_returned_tokens=len(ids) if ids is not None else None,
                            natural_thought_close_returned=bool(ids and ids[-1]==248069) if ids is not None else None,
                            later_Code_action_returned=bool(ids and ids[-1]==248069 and any(
                                x['payload']['sampling_params']['top_k']==20 and x['serial'] in responses for x in later))
                                if ids is not None else None))
                    if ids is not None:generated.extend(ids)
        p=Path(row['outcome']);outcome=json.loads(p.read_text()) if p.exists() else {}
        records.append(dict(task=row['task'],phase=outcome.get('phase'),raw_reward=outcome.get('raw_reward'),
            serialized_stage_requests=len(requests),interventions=interventions))
    all_events=[e for r in records for e in r['interventions']]
    result=dict(at=datetime.now(timezone.utc).isoformat(),started_primary_paths=len(records),
        actual_Native_thought_requests=len(all_events),
        actual_early_requests=sum(e['trigger_reason']=='singleton_support' and e['trigger_at_reply_tokens']<8192 for e in all_events),
        returned_Native_thought_requests=sum(e['physical_return_present'] for e in all_events),
        pending_Native_thought_requests=sum(not e['physical_return_present'] for e in all_events),
        all_observed_history_modes_consistent=all(e['actual_profile_and_history_consistent'] for e in all_events) if all_events else None,
        records=records,task_gain_proven=False,
        scope='Actual formal serialized/returned Native interventions only, independent support-history replay267. '
              'Pending final usage remains None; no fabricated publication vectors or filled task grades. '
              'This inventory is separate from whole-trial publication/density/resource/official-score audits.')
    (ART/'singleton_length_actual_interventions_round272_20261017.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':main()
