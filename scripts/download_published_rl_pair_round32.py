"""One owned bounded download of five published checkpoint files; no retries."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import shutil
import threading
import urllib.request

ROOT=Path('/cpfs01/pnx/power_agent')
OUT=ROOT/'artifacts/RL_published_pair_weights_round32_20261012'
META=ROOT/'artifacts/RL500_same_context_metadata_preparation_round32_20261012'
PROXIES=('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy')


def stamp():return datetime.now(timezone.utc).isoformat()


def main():
    for key in PROXIES:os.environ.pop(key,None)
    plan=json.loads((OUT/'download_plan.json').read_text())
    path=OUT/'owned_download.json'
    if path.exists():raise RuntimeError('Owned download already attempted; no automatic replay')
    report=dict(pid=os.getpid(),started_at=stamp(),phase='downloading_published_checkpoint_pair',
        expected_bytes=plan['expected_file_bytes'],six_proxy_names_present=[x for x in PROXIES if x in os.environ],
        automatic_retry=False,proxy_fallback=False,weight_files=[],model_GPU_API_VM_fit_calls=0)
    lock=threading.Lock()
    def save():
        report['updated_at']=stamp()
        temporary=path.with_suffix('.tmp')
        temporary.write_text(json.dumps(report,indent=2)+'\n');temporary.replace(path)
    save()
    for role,config_name in [('initial','initial_config.json'),('RL500','rl500_config.json')]:
        folder=OUT/role;folder.mkdir(exist_ok=False)
        shutil.copyfile(META/config_name,folder/'config.json')
    shutil.copyfile(META/'initial_model_index.json',OUT/'initial/model.safetensors.index.json')
    jobs=[]
    for model in plan['models']:
        for file in model['files']:
            row=dict(role=model['role'],file=file['file'],expected_bytes=file['bytes'],
                canonical_source=file['url'],phase='not_requested',actual_bytes=0)
            report['weight_files'].append(row);jobs.append((row,file))
    save()
    def transfer(row,file):
        folder=OUT/row['role'];partial=folder/(file['file']+'.partial')
        try:
            with lock:row.update(phase='request_started',started_at=stamp());save()
            request=urllib.request.Request(file['url']+'?download=true',headers={'Cache-Control':'no-cache'})
            with urllib.request.urlopen(request,timeout=180)as response:
                status=response.status;length=response.headers.get('Content-Length')
                if status!=200:raise RuntimeError('Whole published file request did not return200')
                if length is not None and int(length)!=file['bytes']:
                    raise RuntimeError('Published expected size differs from returned size')
                with lock:row.update(phase='streaming',http_status=status,reported_content_length=length);save()
                downloaded=0
                with partial.open('xb')as target:
                    while downloaded<file['bytes']:
                        chunk=response.read(min(8*1024*1024,file['bytes']-downloaded))
                        if not chunk:break
                        target.write(chunk);downloaded+=len(chunk)
                        if downloaded%(64*1024*1024)==0:
                            with lock:row['actual_bytes']=downloaded;save()
                    if downloaded!=file['bytes']:
                        raise RuntimeError('Incomplete checkpoint file; partial retained without retry')
                    if response.read(1):raise RuntimeError('Published file exceeds expected byte cap')
                with lock:row['actual_bytes']=downloaded;save()
            partial.rename(folder/file['file'])
            with lock:row.update(phase='complete',ended_at=stamp(),path=str(folder/file['file']));save()
        except Exception as error:
            with lock:
                row.update(phase='failed_no_retry',ended_at=stamp(),error_type=type(error).__name__,
                    error=str(error),actual_bytes=partial.stat().st_size if partial.exists()else 0)
                save()
    with ThreadPoolExecutor(max_workers=5)as executor:
        list(executor.map(lambda job:transfer(*job),jobs))
    report.update(phase='terminal_checkpoint_pair_complete'if all(r['phase']=='complete'for r in report['weight_files'])else'terminal_checkpoint_transfer_failure_no_retry',
        finished_at=stamp(),actual_bytes=sum(r['actual_bytes']for r in report['weight_files']))
    save();print(json.dumps(dict(phase=report['phase'],actual_bytes=report['actual_bytes'],pid=os.getpid())),flush=True)


if __name__=='__main__':main()
