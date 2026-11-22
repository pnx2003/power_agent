"""Observe live full89 workers, actual request caps, setup phases, and grades."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
import urllib.request

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(ROOT))
from scripts.shared_endpoint_actor_reservations import process_live
from scripts.tb21_grounded_repair_round73 import write
from scripts.tb21_full80k_round84 import official_score_valid

QUEUE=ROOT/'artifacts/tb21_full80k_queue_round84_20261013.json'
OUTPUT=ROOT/'artifacts/full80k_live_monitor_round85_20261013.json'
HEALTH_URL='http://127.0.0.1:18600/health'


def observe():
    queue=json.loads(QUEUE.read_text())
    jobs=[]
    for row in queue['rows']:
        if row['stage']!='full89':
            continue
        file=Path(row['outcome'])
        outcome=json.loads(file.read_text()) if file.exists() else {}
        live=process_live(row['pid']) if row.get('pid') else False
        rpc=file.parent/'physical-rpc.jsonl'
        calls=[json.loads(s) for s in rpc.read_text().splitlines()] if rpc.exists() else []
        log=file.parent/'trial.log'
        text=log.read_text(errors='replace') if log.exists() else ''
        if outcome.get('phase')=='terminal':
            phase='terminal'
        elif '[agentbay] scoring in the live container' in text:
            phase='official_verifier_or_cleanup'
        elif calls:
            phase='actor_running'
        elif '[agentbay] pulling image' in text:
            phase='environment_preparation'
        elif file.exists():
            phase='environment_preparation'
        elif live:
            phase='waiting_admission'
        else:
            phase='registered' if row['phase']=='registered' else 'worker_ended_without_outcome'
        positive=[c.get('requested_output') for c in calls if (c.get('requested_output') or 0)>0]
        score_verified=official_score_valid(outcome)
        verified=score_verified and bool(outcome.get('output_charge_verified'))
        jobs.append(dict(task=row['task'],arm=row['arm'],pid=row.get('pid'),worker_live=live,
            phase=phase,driver_phase=row['phase'],started_at=outcome.get('started_at'),
            latest_trial_log_at=datetime.fromtimestamp(log.stat().st_mtime,timezone.utc).isoformat() if log.exists() else None,
            returned_generation_requests=len(positive),returned_zero_output_score_requests=sum(c.get('requested_output')==0 for c in calls),
            observed_positive_request_caps=sorted(set(positive)),
            positive_requests_all_allow80000=all(x==80000 for x in positive) if positive else None,
            known_physical_output=sum(c.get('usage',{}).get('completion_tokens',0) for c in calls),
            known_physical_input=sum(c.get('usage',{}).get('prompt_tokens',0) for c in calls),
            raw_reward=outcome.get('raw_reward'),verified=verified,score_verified=score_verified,
            cost_verified=bool(outcome.get('output_charge_verified')),
            physical_RPC=outcome.get('physical_RPC'),
            original_exception=outcome.get('original_exception'),outcome=str(file)))
    try:
        health=urllib.request.urlopen(HEALTH_URL,timeout=3).status
    except Exception as error:
        health=type(error).__name__
    terminal=[x for x in jobs if x['phase']=='terminal']
    valid=[x for x in terminal if x['verified']]
    scores=[x for x in terminal if x['score_verified']]
    by={(x['task'],x['arm']):x for x in scores}
    pairs=[(task,by[task,'full_semantic80k'],by[task,'base80k'])
        for task in sorted({x['task'] for x in scores})
        if (task,'full_semantic80k') in by and (task,'base80k') in by]
    score_pairs=dict(evaluable_pairs=len(pairs),tasks=[t for t,_,_ in pairs],
        method_successes=sum(a['raw_reward']==1 for _,a,_ in pairs),
        base_successes=sum(b['raw_reward']==1 for _,_,b in pairs),
        wins=sum(a['raw_reward']>b['raw_reward'] for _,a,b in pairs),
        losses=sum(a['raw_reward']<b['raw_reward'] for _,a,b in pairs),
        paired_costs_closed=sum(a['cost_verified'] and b['cost_verified'] for _,a,b in pairs),
        complete89_scores=len(pairs)==89)
    result=dict(at=datetime.now(timezone.utc).isoformat(),monitor_pid=os.getpid(),
        coordinator_pid=queue['pid'],coordinator_live=process_live(queue['pid']),coordinator_phase=queue['phase'],
        health=health,formal_trials=178,observed_formal_rows=len(jobs),
        phases=dict(Counter(x['phase'] for x in jobs)),verified_terminal=len(valid),
        terminal_unscored_or_invalid=len(terminal)-len(valid),
        score_verified_terminal=len(scores),official_score_pairs=score_pairs,
        cost_incomplete_scored_cells=[dict(task=x['task'],arm=x['arm'],reward=x['raw_reward'],
            physical_RPC=x['physical_RPC'],outcome=x['outcome']) for x in scores if not x['cost_verified']],
        observed_graded_cells_not_retried_for_cost=True,
        returned_generation_requests=sum(x['returned_generation_requests'] for x in jobs),
        returned_critic_score_requests=sum(x['returned_zero_output_score_requests'] for x in jobs),
        known_physical_output=sum(x['known_physical_output'] for x in jobs),
        observed_non80000_requests=[dict(task=x['task'],arm=x['arm'],caps=x['observed_positive_request_caps'])
            for x in jobs if x['positive_requests_all_allow80000'] is False],jobs=jobs)
    write(OUTPUT,result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--watch',action='store_true')
    args=parser.parse_args()
    previous=None
    while True:
        result=observe()
        summary={k:result[k] for k in ('coordinator_live','health','phases','verified_terminal','terminal_unscored_or_invalid','returned_generation_requests','returned_critic_score_requests','known_physical_output')}
        if summary!=previous:
            print(json.dumps(summary),flush=True)
            previous=summary
        if not args.watch or result['phases'].get('terminal',0)==178:
            break
        time.sleep(45)
