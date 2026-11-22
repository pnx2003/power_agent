"""Run one model's registered new-benchmark Base/main pair."""
import argparse
import importlib
import json
import os
from pathlib import Path
import sys

ROOT=Path('/cpfs01/pnx/power_agent');sys.path.insert(0,str(ROOT))
D=ROOT/'artifacts/glm_new_benchmarks_round548_20261107'

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--benchmark',choices=['deepswe','saas'],required=True)
    parser.add_argument('--campaign-dir',type=Path,default=D)
    args=parser.parse_args()
    campaign=args.campaign_dir
    protocol=json.loads((campaign/'protocol.json').read_text())
    for key in list(os.environ):
        if key.lower() in ('http_proxy','https_proxy','all_proxy'):os.environ.pop(key)
    os.environ.update(AGENTBAY_LOG_LEVEL='CRITICAL',NEW_BENCH_CAMPAIGN_ROOT=str(campaign),
        NEW_BENCH_DEEPSWE_WORKERS=str(protocol.get('deepswe_workers',12)),
        NEW_BENCH_SAAS_WORKERS=str(protocol.get('saas_workers',8)))
    if protocol[args.benchmark+'_jobs'][0]['tag']=='glm':
        os.environ['GLM145_API_KEY']=json.loads(Path('/cpfs01/pnx/.codex_lhy/glm145_probe_private.json').read_text())['key']
    module=importlib.import_module('scripts.queue_deepswe_round538' if args.benchmark=='deepswe' else 'scripts.queue_saas_agentbay_round538')
    module.D=campaign
    # Pilot adoption is model-specific. The original pilots used Qwen3.5.
    module.reserved=lambda *args:False
    module.adopt=lambda *args:None
    module.drained=lambda *args:True
    module.main()

if __name__=='__main__':main()
