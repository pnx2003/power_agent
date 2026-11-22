"""Restore the six original image archives on the controller, outside the VMs."""
import concurrent.futures
import json
import os
from pathlib import Path
import re
import subprocess
import tarfile
import threading
import time

R=Path('/cpfs01/pnx/power_agent')
D=R/'artifacts/infrastructure_repair_round588_20261113'
Q=R/'artifacts/qwen35_paper_gaps_round579_20261112'
LOCK=threading.Lock()


def main():
    env={k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')}
    job=json.loads((Q/'jobs/sentinel_tb_full/job.json').read_text())
    templates=json.loads((Q/'terminal_source/templates.json').read_text())
    rows=[]
    for task in job['seed_tasks']:
        if task in job['preloaded_image_tasks']:continue
        kw=templates[task]['environment']['kwargs']
        rows.append(dict(task=task,published=kw['original_published_image'],archive=kw['original_archive'],phase='queued'))
    def save():
        p=D/'images.json';t=p.with_suffix('.tmp588');t.write_text(json.dumps(dict(at=time.time(),images=rows),indent=2));t.replace(p)
    def fetch(row):
        target=Path(row['archive']);target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            with LOCK:row['phase']='ready';save()
            return
        with LOCK:row['phase']='downloading';save()
        partial=target.with_suffix('.partial588')
        try:
            result=subprocess.run([str(D/'tools/crane'),'pull','--platform','linux/amd64','--format','tarball',row['published'],str(partial)],env=env,capture_output=True,timeout=1800)
            if result.returncode:
                message=result.stderr.decode(errors='replace')[-1200:]
                message=re.sub(r'https?://[^\s\"]+','<download URL>',message)
                message=re.sub(r'[0-9a-f]{32,}','<reference>',message)
                raise RuntimeError(message)
            with tarfile.open(partial) as archive:
                manifests=json.load(archive.extractfile('manifest.json'))
            if not any(row['published'] in x.get('RepoTags',[]) for x in manifests):
                raise RuntimeError('Published image tag is absent from its restored archive')
            partial.replace(target)
            with LOCK:row.update(phase='ready',bytes=target.stat().st_size);save()
        except Exception as error:
            with LOCK:row.update(phase='failed',error=str(error));save()
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(fetch,rows))
    print(json.dumps(dict(ready=sum(x['phase']=='ready' for x in rows),total=len(rows))))


if __name__=='__main__':main()
