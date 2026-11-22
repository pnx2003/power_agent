"""Read actual child, RPC, checker and verifier progress without relaunching."""
from datetime import datetime,timezone
import argparse
import json
from pathlib import Path

ROOT=Path('/cpfs01/pnx/power_agent')


def alive(pid):
    try:return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[0]!='Z'
    except (FileNotFoundError,TypeError):return False


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--brief',action='store_true');args=parser.parse_args()
    records=[];queues=[]
    for suffix in ['round51']:
        p=ROOT/f'artifacts/opus_coach_owned_queue_{suffix}_20261013.json'
        if not p.exists():continue
        q=json.loads(p.read_text());queues.append(dict(round=suffix,phase=q['phase'],pid=q['pid'],live=alive(q['pid'])))
        for row in q['rows']:
            if not row.get('pid'):continue
            base=Path(row['outcome']).parent;out=Path(row['outcome'])
            result=json.loads(out.read_text())if out.exists()else{}
            events=base/'agent/cumulative_mcmc_events.jsonl';checks=[];samples=[];references=[];coaches=[];tail=None
            if events.exists():
                for line in events.read_text().splitlines():
                    try:d=json.loads(line)
                    except ValueError:continue
                    tail=d.get('event')
                    if d.get('event')=='public_oracle_check':checks.append(d)
                    elif d.get('event')=='public_reference_observation':references.append(d)
                    elif d.get('event')=='sample':samples.append(d)
                    elif d.get('event')=='opus_coach_response':coaches.append(d)
            usage=base/'physical-rpc-usage.jsonl';requests=0;output=0
            if usage.exists():
                for line in usage.read_text().splitlines():
                    try:d=json.loads(line)
                    except ValueError:continue
                    requests+=d.get('event')=='request_started'
                    if d.get('event')=='response_received':output+=(d.get('usage')or{}).get('completion_tokens',(d.get('usage')or{}).get('output_tokens',0)) or 0
            prep=base/'native_preparation_progress.json'
            prep=json.loads(prep.read_text())if prep.exists()else{}
            records.append(dict(round=suffix,task=row['task'],seed=row['seed'],arm=row['arm'],pid=row['pid'],live=alive(row['pid']),
                phase=result.get('phase'),official_reward=result.get('effective_official_reward'),cleanup=result.get('cleanup_complete'),
                preparation_phase=prep.get('phase'),requests=requests,known_physical_output=output,
                executed_turns=len(samples),last_event=tail,checks=len(checks),
                references=[dict(status=x.get('status'),pairs=x.get('tested'),visible=x.get('feedback_visible'),output_tokens=x.get('actor_output_tokens_at_measurement'))for x in references],
                coach=result.get('opus_coach')or dict(records=[{k:c.get(k) for k in ['status','feedback_visible','output_tokens_charged','stop_reason','seconds','model_reported']}for c in coaches]),
                candidate_checks=[dict(status=x.get('status'),ready=x.get('candidate_ready'),output_tokens=x.get('actor_output_tokens_at_check'),visible=x.get('feedback_visible'))for x in checks if x.get('candidate_ready')or x.get('feedback_visible')],
                withheld_receipt_phrase_in_policy=any('Public reference differential check found an actual mismatch.'in(x.get('input_prompt')or'')for x in samples)if row['arm']=='withheld'else None))
    result=dict(at=datetime.now(timezone.utc).isoformat(),queues=queues,rows=records)
    (ROOT/'artifacts/opus_coach_status_readback_round51_20261013.json').write_text(json.dumps(result,indent=2)+'\n')
    if args.brief:
        print(json.dumps(dict(at=result['at'],queues=queues,
            completed=[{k:r[k]for k in ['round','task','seed','arm','official_reward','cleanup']}for r in records if r['phase']=='native_trial_finalized'],
            active_actor=[{k:r[k]for k in ['round','task','seed','arm','requests','known_physical_output','executed_turns','candidate_checks','references','coach']}for r in records if r['live']and r['requests']>0],
            preparing_or_awaiting=sum(r['live']and r['requests']==0 for r in records))))
    else:print(json.dumps(result))


if __name__=='__main__':main()
