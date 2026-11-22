"""Explicit once continuation of the terminal owner's uncovered range suffixes."""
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
OLD=ROOT/'parallel_range_continuation/receipt.json'
OUT=ROOT/'uncovered_suffix_continuation'
PROXIES=('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy')


def stamp():return datetime.now(timezone.utc).isoformat()


def source_terminal(old):
    pid=old['pid'];path=Path(f'/proc/{pid}/stat')
    try:status=path.read_text().split(') ',1)[1].split()[0]
    except(FileNotFoundError,ProcessLookupError):status='missing'
    if status not in('missing','Z','X'):raise RuntimeError('Source download owner is still live; do not mutate')
    if not old['phase'].startswith('terminal_'):raise RuntimeError('Source receipt is not terminal')
    return dict(pid=pid,actual_state=status,phase=old['phase'],checked_at=stamp())


def coverage(intervals,total):
    cursor=0
    for start,end in sorted(intervals):
        if start>cursor:return False
        cursor=max(cursor,end)
    return cursor==total


def main():
    for key in PROXIES:os.environ.pop(key,None)
    old=json.loads(OLD.read_text());terminal=source_terminal(old)
    OUT.mkdir(exist_ok=False);shutil.copyfile(OLD,OUT/'source_terminal_receipt.json')
    files=[];gaps=[]
    for item in old['files']:
        key=(item['role'],item['file']);final=ROOT/item['role']/item['file']
        ranges=[r for r in old['ranges']if(r['role'],r['file'])==key]
        position=item['prefix_bytes']
        for r in sorted(ranges,key=lambda r:r['start']):
            if r['start']!=position or r['expected_bytes']!=r['end']-r['start']+1:
                raise RuntimeError('Source declared ranges do not partition the file suffix')
            if not 0<=r['actual_bytes']<=r['expected_bytes']:raise RuntimeError('Source actual-byte count invalid')
            if r['actual_bytes']:
                expected=f"bytes {r['start']}-{r['end']}/{item['expected_bytes']}"
                if r.get('http_status')!=206 or r.get('content_range')!=expected:
                    raise RuntimeError('Source nonempty range lacks validated exact 206 interval')
            position=r['end']+1
            if r['actual_bytes']<r['expected_bytes']:
                start=r['start']+r['actual_bytes']
                gaps.append(dict(role=item['role'],file=item['file'],start=start,end=r['end'],
                    expected_bytes=r['end']-start+1,actual_bytes=0,phase='not_requested',
                    source_url=item['source_url'],source_range_start=r['start'],
                    source_range_actual_bytes=r['actual_bytes']))
        if position!=item['expected_bytes']:raise RuntimeError('Source suffix partition does not reach expected end')
        complete=item['phase']in('already_complete','complete_final_file')
        if complete and(not final.is_file()or final.stat().st_size!=item['expected_bytes']):
            raise RuntimeError('Previously complete final file absent or wrong size')
        files.append(dict(role=item['role'],file=item['file'],expected_bytes=item['expected_bytes'],
            prefix_bytes=item['prefix_bytes'],source_working=item.get('working_path'),final_path=str(final),
            phase='already_complete'if complete else'pending_copy_preserved_working',
            already_complete=complete))
    plan=dict(at=stamp(),source_receipt=str(OLD),source_owner=terminal,source_ranges=len(old['ranges']),
        missing_suffixes=len(gaps),expected_gap_bytes=sum(r['expected_bytes']for r in gaps),
        max_parallel_requests=8,automatic_retry=False,proxy_fallback=False,
        six_proxy_names_present=[k for k in PROXIES if k in os.environ],files=files,ranges=gaps,
        copy_old_working_before_pwrite=True,model_GPU_API_VM_actor_fit_calls=0)
    (OUT/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    report=dict(plan,pid=os.getpid(),started_at=stamp(),phase='copying_preserved_working_files',actual_gap_bytes=0)
    path=OUT/'receipt.json';lock=threading.Lock();descriptors={}
    def save():
        report['updated_at']=stamp();report['actual_gap_bytes']=sum(r['actual_bytes']for r in gaps)
        temporary=OUT/'receipt.tmp';temporary.write_text(json.dumps(report,indent=2)+'\n');temporary.replace(path)
    save()
    for row in files:
        if row['already_complete']:continue
        source_terminal(old)
        working=OUT/(row['role']+'_'+row['file']+'.working')
        shutil.copyfile(row['source_working'],working)
        descriptors[(row['role'],row['file'])]=os.open(working,os.O_RDWR)
        row.update(phase='preserved_copy_ready',working_path=str(working),copied_source_bytes=working.stat().st_size)
        save()
    report['phase']='explicit_uncovered_suffix_ranges_running';save()
    def transfer(gap):
        try:
            with lock:gap.update(phase='requested',started_at=stamp());save()
            opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
            request=urllib.request.Request(gap['source_url']+'?download=true',
                headers={'Range':f"bytes={gap['start']}-{gap['end']}",'Cache-Control':'no-cache'})
            with opener.open(request,timeout=180)as response:
                total=next(r['expected_bytes']for r in files if(r['role'],r['file'])==(gap['role'],gap['file']))
                cr=response.headers.get('Content-Range','');match=re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',cr)
                length=response.headers.get('Content-Length')
                if response.status!=206 or match is None or tuple(map(int,match.groups()))!=(gap['start'],gap['end'],total):
                    raise RuntimeError('Exact missing suffix Range not honored; no full-file fallback')
                if length is not None and int(length)!=gap['expected_bytes']:
                    raise RuntimeError('Content-Length differs from exact requested missing suffix')
                with lock:gap.update(phase='streaming',http_status=206,content_range=cr);save()
                used=0;fd=descriptors[(gap['role'],gap['file'])]
                while used<gap['expected_bytes']:
                    data=response.read(min(8*1024*1024,gap['expected_bytes']-used))
                    if not data:break
                    offset=0
                    while offset<len(data):
                        count=os.pwrite(fd,data[offset:],gap['start']+used)
                        if count<=0:raise RuntimeError('Local pwrite did not advance')
                        offset+=count;used+=count
                        with lock:gap['actual_bytes']=used
                    if used%(64*1024*1024)==0:
                        with lock:save()
                if used!=gap['expected_bytes']:raise RuntimeError('Missing suffix stream ended early; no automatic retry')
            with lock:gap.update(phase='complete',ended_at=stamp());save()
        except Exception as error:
            with lock:gap.update(phase='failed_no_retry',error_type=type(error).__name__,error=str(error),ended_at=stamp());save()
    with ThreadPoolExecutor(max_workers=8)as executor:list(executor.map(transfer,gaps))
    for row in files:
        if row['already_complete']:continue
        key=(row['role'],row['file']);fd=descriptors[key];os.fsync(fd);os.close(fd)
        intervals=[(0,row['prefix_bytes'])]
        intervals += [(r['start'],r['start']+r['actual_bytes'])for r in old['ranges']
            if(r['role'],r['file'])==key and r['actual_bytes']]
        intervals += [(r['start'],r['start']+r['actual_bytes'])for r in gaps
            if(r['role'],r['file'])==key and r['actual_bytes']]
        full=coverage(intervals,row['expected_bytes']);row['combined_source_and_gap_coverage_complete']=full
        if full:
            working=Path(row['working_path']);final=Path(row['final_path'])
            if working.stat().st_size!=row['expected_bytes']:raise RuntimeError('Completed file size differs from coverage')
            if final.exists():raise RuntimeError('Another owner already published this file')
            working.rename(final);row.update(phase='complete_final_file',actual_final_bytes=final.stat().st_size)
        else:row['phase']='incomplete_suffixes_preserved'
    report.update(phase='terminal_all_published_files_complete'if all(r['phase']in('already_complete','complete_final_file')for r in files)
        else'terminal_incomplete_suffixes_no_retry',finished_at=stamp());save()
    print(json.dumps(dict(pid=os.getpid(),phase=report['phase'],actual_gap_bytes=report['actual_gap_bytes'])),flush=True)


if __name__=='__main__':main()
