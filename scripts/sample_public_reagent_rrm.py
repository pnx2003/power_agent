"""Small deterministic public data sample for schema/label audit, not actor fitting."""
import concurrent.futures
from datetime import datetime,timezone
import json
from pathlib import Path
import requests

ROOT=Path('/cpfs01/pnx/power_agent')
PATH=ROOT/'artifacts/public_reagent_rrm_sample_20261011.json'


def fetch(offset):
    params=dict(dataset='bunny127/Reagent-RRM-SFT-28K',config='default',split='train',offset=offset,length=16)
    session=requests.Session();session.trust_env=False
    try:r=session.get('https://datasets-server.huggingface.co/rows',params=params,timeout=30)
    except requests.RequestException:
        session.trust_env=True;r=session.get('https://datasets-server.huggingface.co/rows',params=params,timeout=30)
    r.raise_for_status();data=r.json()
    return dict(offset=offset,rows=data['rows'],features=data['features'],total_rows=data.get('num_rows_total'))


def main():
    if PATH.exists():print(json.dumps(dict(path=str(PATH),status='already_downloaded')));return
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:pages=list(pool.map(fetch,[0,1024,10000,20000]))
    out=dict(at=datetime.now(timezone.utc).isoformat(),dataset='bunny127/Reagent-RRM-SFT-28K',pages=pages,
        sampling='Four deterministic offsets, sixteen rows each; convenience schema sample, not representative or task-disjoint.',
        actor_parameters_fitted=False,online_hidden_verifier_used=False)
    PATH.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(dict(path=str(PATH),rows=sum(len(p['rows']) for p in pages))))


if __name__=='__main__':main()
