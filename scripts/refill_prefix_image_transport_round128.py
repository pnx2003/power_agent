"""Replace only unstarted transports and cleaned zero-model-call archive failures."""
import json
from pathlib import Path
import sys
from datetime import datetime,timezone

ROOT=Path('/cpfs01/pnx/power_agent');ART=ROOT/'artifacts'
sys.path[:0]=[str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
from scripts.shared_endpoint_actor_reservations import process_live

def save(path,d):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2)+'\n');tmp.replace(path)

def main():
    folder=ART/'terminal_bench_image_relay_tarball_fix1_round128_20261016';folder.mkdir(exist_ok=True)
    for tag in ['qwen35_prefix_value_full_round128_20261016','qwen35_prefix_native_baseline_round129_20261016']:
        mp=ART/('tb21_manifest_'+tag+'.json');qp=ART/('tb21_queue_'+tag+'.json');m=json.loads(mp.read_text());q=json.loads(qp.read_text());assert not process_live(q['pid'])
        backup=ART/('before_tarball_fix1_'+qp.name)
        if not backup.exists():save(backup,q);save(ART/('before_tarball_fix1_'+mp.name),m)
        refreshed=[]
        for row in q['rows']:
            original=dict(row)
            if row['phase']=='driver_started' and not process_live(row['pid']):row['phase']='driver_terminal'
            path=Path(row['outcome']);outcome=json.loads(path.read_text()) if path.exists() else {}
            failure=(row['phase']=='driver_terminal' and (outcome.get('original_exception') or {}).get('exception_message','').startswith('Original published image archive import failed:'))
            if failure:
                assert outcome['cleanup_complete'] and outcome['physical_RPC']['requests']==0 and outcome.get('raw_reward') is None
                if not any(a['name']==row['name'] for a in m.get('infrastructure_attempts',[])):
                    m.setdefault('infrastructure_attempts',[]).append({**original,'phase':'cleaned_zero_call_transport_failure','physical_RPC':outcome['physical_RPC']})
                row=dict(row,name=row['name']+'_archive_fix1',phase='registered');row.pop('pid',None)
            if row['phase']=='registered':
                cfg=json.loads(Path(original['configuration']).read_text())
                if row['task'] not in ['portfolio-optimization','multi-source-data-merger','pytorch-model-recovery']:
                    cfg['environment']['kwargs']['original_archive']=str(folder/(row['task']+'.tar'))
                    row['archive_ready_file']=str(folder/(row['task']+'-ready.json'))
                if failure:
                    cfg['trial_name']=row['name'];row['configuration']=str(Path(row['configuration']).parent/(row['name']+'.json'));row['outcome']=str(Path(cfg['trials_dir'])/row['name']/'outcome.json')
                save(Path(row['configuration']),cfg)
            refreshed.append(row)
        q['rows']=refreshed;q['phase']='transport_format_fix_registered';q['transport_fix_at']=datetime.now(timezone.utc).isoformat();m['rows']=refreshed
        if 'images' in m:
            for image in m['images']:
                image.update(archive=str(folder/(image['task']+'.tar')),ready=str(folder/(image['task']+'-ready.json')),phase='registered')
        m['archive_format_fix']=dict(format='tarball',image_tags_and_method_unchanged=True,old_legacy_archives_retained=True,active_workers_preserved=True)
        save(mp,m);save(qp,q)
        print(tag,'refills',len(m.get('infrastructure_attempts',[])))
    p=ROOT/'scripts/prepare_prefix_value_images_round128.py';s=p.read_text().replace("STATE=ART/'prefix_value_image_transport_round128_20261016.json'","STATE=ART/'prefix_value_image_transport_tarball_fix1_round128_20261016.json'")
    s=s.replace("'--format','legacy','--cache_path',str(CACHE)","'--format','tarball'")
    (ROOT/'scripts/prepare_prefix_value_images_tarball_fix1_round128.py').write_text(s)

if __name__=='__main__':main()
