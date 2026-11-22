"""Explicit continuation of retained prefixes in disjoint parallel byte ranges."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import re
import shutil
import threading
import urllib.request

ROOT=Path('/cpfs01/pnx/power_agent/artifacts/RL_published_pair_weights_round32_20261012')
PROXIES=('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy')


def stamp():return datetime.now(timezone.utc).isoformat()


def main():
    for key in PROXIES:os.environ.pop(key,None)
    plan=json.loads((ROOT/'parallel_range_continuation_plan.json').read_text())
    out=ROOT/'parallel_range_continuation';out.mkdir(exist_ok=False)
    report=dict(pid=os.getpid(),phase='explicit_parallel_remaining_ranges',started_at=stamp(),
        old_owner_cancellation=plan['old_owner_cancellation'],retained_prefix_bytes=plan['retained_prefix_bytes'],
        expected_new_bytes=plan['expected_new_bytes'],automatic_retry=False,proxy_fallback=False,
        six_proxy_names_present=[key for key in PROXIES if key in os.environ],max_parallel_requests=8,
        model_GPU_actor_API_VM_fit_calls=0,files=[],ranges=[])
    path=out/'receipt.json';lock=threading.Lock()
    def save():
        report['updated_at']=stamp();tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(report,indent=2)+'\n');tmp.replace(path)
    save();descriptors={};groups=[]
    for item in plan['files']:
        row=dict(item,phase='already_complete'if item['already_complete']else'assembling_disjoint_ranges')
        report['files'].append(row)
        if item['already_complete']:continue
        working=out/(item['role']+'_'+item['file']+'.working')
        if item['source_prefix']:shutil.copyfile(item['source_prefix'],working)
        else:working.touch(exist_ok=False)
        descriptors[(item['role'],item['file'])]=os.open(working,os.O_RDWR)
        row['working_path']=str(working)
        chunks=[]
        for start in range(item['prefix_bytes'],item['expected_bytes'],256*1024*1024):
            end=min(start+256*1024*1024,item['expected_bytes'])-1
            chunk=dict(role=item['role'],file=item['file'],start=start,end=end,
                expected_bytes=end-start+1,actual_bytes=0,phase='not_requested',source_url=item['source_url'])
            chunks.append(chunk);report['ranges'].append(chunk)
        groups.append(chunks)
    jobs=[group[index]for index in range(max(map(len,groups),default=0))for group in groups if index<len(group)]
    save()
    def transfer(chunk):
        try:
            with lock:chunk.update(phase='requested',started_at=stamp());save()
            request=urllib.request.Request(chunk['source_url']+'?download=true',
                headers={'Range':f"bytes={chunk['start']}-{chunk['end']}",'Cache-Control':'no-cache'})
            with urllib.request.urlopen(request,timeout=180)as response:
                cr=response.headers.get('Content-Range','')
                match=re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',cr)
                total=next(x['expected_bytes']for x in report['files']if x['role']==chunk['role']and x['file']==chunk['file'])
                if response.status!=206 or match is None or tuple(map(int,match.groups()))!=(chunk['start'],chunk['end'],total):
                    raise RuntimeError('Exact requested disjoint range not honored; no full-file fallback')
                with lock:chunk.update(phase='streaming',http_status=206,content_range=cr);save()
                used=0;fd=descriptors[(chunk['role'],chunk['file'])]
                while used<chunk['expected_bytes']:
                    body=response.read(min(8*1024*1024,chunk['expected_bytes']-used))
                    if not body:break
                    written=os.pwrite(fd,body,chunk['start']+used)
                    if written!=len(body):raise RuntimeError('Short local write; retain coverage without marking complete')
                    used+=len(body)
                    with lock:chunk['actual_bytes']=used
                    if used%(64*1024*1024)==0:
                        with lock:save()
                if used!=chunk['expected_bytes']:raise RuntimeError('Range stream ended early; no automatic retry')
            with lock:chunk.update(phase='complete',ended_at=stamp());save()
        except Exception as error:
            with lock:
                chunk.update(phase='failed_no_retry',error_type=type(error).__name__,error=str(error),ended_at=stamp());save()
    with ThreadPoolExecutor(max_workers=8)as executor:list(executor.map(transfer,jobs))
    for row in report['files']:
        if row['already_complete']:continue
        key=(row['role'],row['file']);os.fsync(descriptors[key]);os.close(descriptors[key])
        chunks=[r for r in report['ranges']if(r['role'],r['file'])==key]
        if all(r['phase']=='complete'for r in chunks):
            working=Path(row['working_path']);assert working.stat().st_size==row['expected_bytes']
            final=ROOT/row['role']/row['file']
            if final.exists():raise RuntimeError('Final file appeared under another owner')
            working.rename(final);row.update(phase='complete_final_file',final_path=str(final))
        else:row.update(phase='incomplete_ranges_preserved')
    report.update(phase='terminal_all_published_files_complete'if all(x['phase']in('already_complete','complete_final_file')for x in report['files'])else'terminal_incomplete_ranges_no_retry',
        actual_new_bytes=sum(x['actual_bytes']for x in report['ranges']),finished_at=stamp())
    save();print(json.dumps(dict(pid=os.getpid(),phase=report['phase'],actual_new_bytes=report['actual_new_bytes'])),flush=True)


if __name__=='__main__':main()
