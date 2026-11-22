"""Pause remote admissions; preserve live trials and stop only proved preclaim waiters."""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import signal
import sys

ROOT=Path('/cpfs01/pnx/power_agent');ART=ROOT/'artifacts';sys.path.insert(0,str(ROOT))
from scripts.shared_endpoint_actor_reservations import locked_registry,process_live
REMOTE='http://109.22.128.147:18600/v1'
PAUSE=ART/'prefix_value_paused_endpoints_round129_20261016.json'
TAGS=['qwen35_prefix_value_full_round128_20261016','qwen35_prefix_native_baseline_round129_20261016']

def save(path,data):
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(data,indent=2)+'\n');temporary.replace(path)

def main():
    at=datetime.now(timezone.utc).isoformat();save(PAUSE,{REMOTE:dict(at=at,reason='Model endpoint connection refused; preserve infrastructure-interrupted attempts separately.')})
    for tag in TAGS:
        qp=ART/('tb21_queue_'+tag+'.json');q=json.loads(qp.read_text())
        if process_live(q['pid']):os.kill(q['pid'],signal.SIGTERM)
        backup=ART/('before_remote147_outage1_'+qp.name)
        if not backup.exists():save(backup,q)
        stopped=[]
        with locked_registry() as registry:
            owners={r['owner_pid'] for r in registry['reservations']}
            for row in q['rows']:
                pid=row.get('pid')
                if row['endpoint']!=REMOTE or row['phase']!='driver_started' or not pid:continue
                directory=Path(row['outcome']).parent
                if pid not in owners and not directory.exists():
                    if process_live(pid):os.kill(pid,signal.SIGTERM)
                    stopped.append(dict(name=row['name'],pid=pid,reason='No reservation, trial directory or model work; stopped while registry was locked.'))
                    row.update(phase='registered');row.pop('pid',None)
                    log=ROOT/'logs'/(row['name']+'.log')
                    if log.exists():log.rename(log.with_name(log.stem+'.preclaim_before_remote147_outage1.log'))
        q.update(phase='remote147_admission_paused',remote_admission_pause_at=at,preclaim_waiters_stopped=stopped);save(qp,q)
        mp=ART/('tb21_manifest_'+tag+'.json');m=json.loads(mp.read_text());m.setdefault('endpoint_outages',[]).append(dict(endpoint=REMOTE,at=at,admission_paused=True,preclaim_waiters_stopped=stopped));save(mp,m)
        script=ROOT/'scripts'/('tb21_prefix_value_full_round128.py' if 'full_' in tag else 'tb21_prefix_native_baseline_round129.py')
        text=script.read_text();old="        for row in state['rows']:\n            if row['phase']!='registered'"
        new="""        pause_path=ART/'prefix_value_paused_endpoints_round129_20261016.json'
        paused=json.loads(pause_path.read_text()) if pause_path.exists() else {}
        for row in state['rows']:
            if row['endpoint'] in paused:continue
            if row['phase']!='registered'"""
        if 'pause_path=ART/' not in text:
            assert old in text;text=text.replace(old,new);script.write_text(text);(Path(m['source_snapshot'])/'scripts'/script.name).write_text(text)
        print(tag,'proved preclaim waiters stopped',len(stopped))

if __name__=='__main__':main()
