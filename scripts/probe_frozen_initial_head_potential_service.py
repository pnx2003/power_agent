"""Compare actual local inference to frozen training embeddings, without labels."""
import json
from datetime import datetime,timezone
from pathlib import Path

import numpy as np

from scripts.frozen_initial_head_potential_client import request_score
from scripts.prepare_paired_head_embeddings import candidate_text as frozen_text
from scripts.serve_frozen_initial_head_potential import candidate_text as online_text

ROOT=Path('/cpfs01/pnx/power_agent')


def main():
    directory=ROOT/'artifacts/paired_head_embeddings_round25_final_20261012'
    rows=[json.loads(s)for s in (directory/'input_features.jsonl').read_text().splitlines()]
    values=np.load(directory/'head_embeddings.npy')
    weights=json.loads((ROOT/'artifacts/initial_head_potential_selector_frozen_round25_20261012/manifest.json').read_text())
    checks=[]
    for model in weights['models']:
        index=next(i for i,r in enumerate(rows) if r['model']==model['model'] and r['resource_stratum']=='L8192' and r['public_instruction_group']==0)
        row=rows[index];prefix=row['public_initial_prefix']
        heads=[dict(content=h['raw_response']['content'],reasoning_content=h['raw_response']['reasoning_content'],paid_returned_tokens=h['paid_returned_tokens'])for h in row['heads']]
        text_equal=all(online_text(prefix['root_messages'],prefix['root_prompt'],head)==frozen_text(row,oldhead)for head,oldhead in zip(heads,row['heads']))
        result=request_score(dict(model=row['model'],root_messages=prefix['root_messages'],root_prompt=prefix['root_prompt'],heads=heads,total_token_limit=8192,request_id='round26-offline-source-compatibility-'+row['model']))
        theta=np.load(ROOT/model['coefficients'])
        own=np.stack([np.concatenate([value,[head['paid_returned_tokens']/8192]])for value,head in zip(values[index],heads)])
        expected=own@theta
        difference=float(np.max(np.abs(np.array(result['potentials'])-expected)))
        checks.append(dict(model=row['model'],exact_text_rendering_match=text_equal,
            maximum_potential_difference=difference,actual_encoder_seconds=result['encoder_seconds'],
            actual_client_elapsed_seconds=result['client_elapsed_seconds'],encoder_tokens=result['encoder_raw_token_lengths'],
            returned_decode_tokens=result['returned_tokens'],passed=text_equal and difference<1e-7))
    report=dict(at=datetime.now(timezone.utc).isoformat(),passed=all(r['passed']for r in checks),checks=checks,
        real_local_encoder_calls=2,actor_endpoint_calls=0,VM_calls=0,labels_read=False,heldout_read=False,
        scope='Real GPU inference parity on two existing public training heads; not deployment quality or fair-budget comparison')
    path=ROOT/'artifacts/initial_head_potential_service_probe_round26_20261012.json'
    path.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
    if not report['passed']:raise AssertionError('Actual service inference differs from frozen scoring hypothesis')


if __name__=='__main__':main()
