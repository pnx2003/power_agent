"""Record native service load and local GPU utilization during the fixed campaign."""
import concurrent.futures
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request
R=Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(R))
from scripts.run_paper_confirmation_round628 import D,live,write
from scripts.recover_method_round627 import HOSTS


def probe(host):
    try:
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(host+'/get_load',timeout=5) as response:
            return dict(host=host,healthy=True,load=json.load(response))
    except Exception as error:
        return dict(host=host,healthy=False,error=str(error))


def main():
    for key in list(os.environ):
        if key.lower() in ['http_proxy','https_proxy','all_proxy']:os.environ.pop(key)
    window=json.loads((D/'window.json').read_text())
    while time.time()<window['deadline_epoch']:
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            hosts=list(pool.map(probe,HOSTS))
        result=subprocess.run(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used',
            '--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10)
        status=json.loads((D/'status.json').read_text())
        row=dict(at=time.time(),utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            endpoints=hosts,local_gpus=result.stdout.strip(),
            occupied_slots=status['occupied_slots'],completed_tasks=status['completed_tasks'],
            manager_alive=live(status['manager_pid']))
        write(D/'utilization_latest.json',row)
        with (D/'utilization.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')
        if (D/'finished.json').exists():break
        time.sleep(60)


if __name__=='__main__':main()
