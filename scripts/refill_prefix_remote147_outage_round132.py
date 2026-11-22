"""Register replacements only for cleaned, ungraded network-interrupted trials."""
from datetime import datetime,timezone
import argparse
import json
import os
from pathlib import Path
import signal
import sys

ROOT=Path('/cpfs01/pnx/power_agent');ART=ROOT/'artifacts';sys.path.insert(0,str(ROOT))
from scripts.shared_endpoint_actor_reservations import process_live
REMOTE='http://109.22.128.147:18600/v1'
TAGS=['qwen35_prefix_value_full_round128_20261016','qwen35_prefix_native_baseline_round129_20261016']

def save(path,data):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(path)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--suffix',default='_remote147_restore1')
    parser.add_argument('--native-only',action='store_true')
    args=parser.parse_args()
    assert (ART/'prefix_value_paused_endpoints_round129_20261016.json').exists()
    for tag in (TAGS[1:] if args.native_only else TAGS):
        qp=ART/('tb21_queue_'+tag+'.json');mp=ART/('tb21_manifest_'+tag+'.json');q=json.loads(qp.read_text());m=json.loads(mp.read_text())
        if process_live(q['pid']):os.kill(q['pid'],signal.SIGTERM)
        old_snapshot=ART/('before'+args.suffix+'_'+qp.name)
        if not old_snapshot.exists():save(old_snapshot,q)
        count=0;rows=[]
        for row in q['rows']:
            original=dict(row);path=Path(row['outcome']);outcome=json.loads(path.read_text()) if path.exists() else {};exception=outcome.get('original_exception') or {}
            network=any(s in exception.get('exception_traceback','') for s in ['ConnectError','RemoteProtocolError','ReadError','Connection refused'])
            eligible=(row['endpoint']==REMOTE and outcome.get('phase')=='terminal' and outcome.get('raw_reward') is None and network and outcome.get('cleanup_complete') and not process_live(row.get('pid')))
            if eligible:
                assert args.suffix not in row['name']
                m.setdefault('infrastructure_attempts',[]).append({**original,'phase':'cleaned_ungraded_endpoint_outage','reason':'Verified147 model endpoint outage, explicit network trace; independent of task score.','physical_RPC':outcome['physical_RPC'],'cleanup_complete':True})
                cfg=json.loads(Path(row['configuration']).read_text());name=row['name']+args.suffix;cfg['trial_name']=name;config=Path(row['configuration']).parent/(name+'.json');save(config,cfg)
                row=dict(row,name=name,configuration=str(config),outcome=str(Path(cfg['trials_dir'])/name/'outcome.json'),phase='registered');row.pop('pid',None)
                count+=1
            rows.append(row)
        m['rows']=rows;q['rows']=rows;q['phase']='remote147_paused_replacements_registered';q['outage_refill_registered_at']=datetime.now(timezone.utc).isoformat()
        m['outage_refill_rule']='Only cleaned, ungraded network-interrupted units; identical policy, task seed, original resources, image and timeouts. Successful/failed valid grades retained. Prior attempts and usage preserved.'
        save(mp,m);save(qp,q);print(tag,'new ungraded outage replacements',count)

if __name__=='__main__':main()
