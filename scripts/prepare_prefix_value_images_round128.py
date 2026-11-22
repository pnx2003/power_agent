"""Fetch the original published task images; no image rebuilding or benchmark code edits."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import tarfile
import threading
import time

ROOT=Path('/cpfs01/pnx/power_agent')
ART=ROOT/'artifacts'
MANIFEST=ART/'tb21_manifest_qwen35_prefix_value_full_round128_20261016.json'
STATE=ART/'prefix_value_image_transport_round128_20261016.json'
CRANE=ART/'registry_transport_tools_round119_20261015/crane'
CACHE=ART/'terminal_bench_image_relay_round128_20261016/layers'
LOCK=threading.Lock()

def stamp():return datetime.now(timezone.utc).isoformat()
def save(path,data):
    path=Path(path);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(path)

def main():
    manifest=json.loads(MANIFEST.read_text());rows=manifest['images'];CACHE.mkdir(exist_ok=True)
    state=dict(pid=__import__('os').getpid(),started_at=stamp(),phase='downloading',images=rows)
    def update(row,**fields):
        with LOCK:
            row.update(fields);state['updated_at']=stamp();save(STATE,state)
    def fetch(row):
        archive=Path(row['archive']);ready=Path(row['ready'])
        if ready.exists():update(row,phase='ready_reused');return
        log=ROOT/'logs'/('round128_image_'+row['task']+'.log')
        for attempt in range(1,4):
            update(row,phase='pulling',attempt=attempt)
            try:
                with log.open('a') as stream:
                    result=subprocess.run([str(CRANE),'pull','--platform','linux/amd64','--format','legacy','--cache_path',str(CACHE),row['published'],str(archive)],stdout=stream,stderr=subprocess.STDOUT,timeout=3600)
                if result.returncode:raise RuntimeError('Original tag pull failed; see '+str(log))
                with tarfile.open(archive) as tar:
                    entries=json.load(tar.extractfile('manifest.json'))
                if not any(row['published'] in e.get('RepoTags',[]) for e in entries):raise RuntimeError('Archive published tag readback mismatch')
                record=dict(task=row['task'],published=row['published'],archive=str(archive),archive_bytes=archive.stat().st_size,original_published_tag_verified=True,image_rebuilt=False,at=stamp())
                save(ready,record);update(row,phase='ready',archive_bytes=record['archive_bytes']);return
            except Exception as error:
                update(row,phase='retry_wait' if attempt<3 else 'failed',error=dict(type=type(error).__name__,message=str(error)))
                if attempt<3:time.sleep(10*attempt)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for future in as_completed([pool.submit(fetch,row) for row in rows]):future.result()
    state.update(phase='complete' if all(r['phase'].startswith('ready') for r in rows) else 'download_failures',finished_at=stamp());save(STATE,state)
    print(json.dumps(dict(phase=state['phase'],ready=sum(r['phase'].startswith('ready') for r in rows),total=len(rows))))

if __name__=='__main__':main()
