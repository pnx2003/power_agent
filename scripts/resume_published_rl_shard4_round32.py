"""One explicit range refill of the interrupted shard; retain original evidence."""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import re
import shutil
import urllib.request

ROOT=Path('/cpfs01/pnx/power_agent/artifacts/RL_published_pair_weights_round32_20261012')


def stamp():return datetime.now(timezone.utc).isoformat()


def main():
    for name in('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy'):os.environ.pop(name,None)
    name='model.safetensors-00004-of-00004.safetensors'
    original=json.loads((ROOT/'owned_download.json').read_text())
    row=next(x for x in original['weight_files']if x['role']=='initial'and x['file']==name)
    if row['phase']!='failed_no_retry':raise RuntimeError('Original transfer must be terminal for this file')
    partial=ROOT/'initial'/(name+'.partial');offset=partial.stat().st_size
    total=row['expected_bytes'];assert 0<offset<total
    out=ROOT/'explicit_shard4_range_refill';out.mkdir(exist_ok=False)
    assembled=out/name;shutil.copyfile(partial,assembled)
    path=out/'receipt.json'
    report=dict(pid=os.getpid(),started_at=stamp(),phase='explicit_range_refill',
        original_owner_pid=original['pid'],original_failure=row,original_partial_preserved=str(partial),
        original_bytes_reused_locally=offset,new_bytes=0,expected_total_bytes=total,
        range=f'bytes={offset}-{total-1}',automatic_retry=False,proxy_fallback=False,
        six_proxy_names_present=[x for x in('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy')if x in os.environ],
        GPU_model_actor_VM_fit_calls=0)
    def save():
        report['updated_at']=stamp();tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(report,indent=2)+'\n');tmp.replace(path)
    save()
    try:
        request=urllib.request.Request(row['canonical_source']+'?download=true',headers={'Range':report['range'],'Cache-Control':'no-cache'})
        with urllib.request.urlopen(request,timeout=180)as response:
            cr=response.headers.get('Content-Range','')
            report.update(http_status=response.status,content_range=cr);save()
            match=re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',cr)
            if response.status!=206 or match is None or tuple(map(int,match.groups()))!=(offset,total-1,total):
                raise RuntimeError('Exact remaining range was not honored; no whole-file fallback')
            with assembled.open('ab')as target:
                while report['new_bytes']<total-offset:
                    chunk=response.read(min(8*1024*1024,total-offset-report['new_bytes']))
                    if not chunk:break
                    target.write(chunk);report['new_bytes']+=len(chunk)
                    if report['new_bytes']%(64*1024*1024)==0:save()
            if assembled.stat().st_size!=total:raise RuntimeError('Explicit refill incomplete; no retry')
        final=ROOT/'initial'/name
        if final.exists():raise RuntimeError('A final file unexpectedly exists; retain refill separately')
        assembled.rename(final)
        report.update(phase='complete_explicit_range_refill',final_path=str(final),actual_final_bytes=final.stat().st_size)
    except Exception as error:
        report.update(phase='failed_explicit_refill_no_retry',error_type=type(error).__name__,error=str(error))
    report['finished_at']=stamp();save();print(json.dumps(dict(phase=report['phase'],new_bytes=report['new_bytes'])),flush=True)


if __name__=='__main__':main()
