"""CPU regression using the exact upstream helper from the147 server commit."""
import ast
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import List,Optional

import torch

ROOT=Path('/cpfs01/pnx/power_agent');sys.path.insert(0,str(ROOT))
from scripts.patch_sglang_prefill_none_round133 import patch_source
DEST=ROOT/'artifacts/sglang_prefill_none_round133_20261016'


def load(source):
    function=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='get_token_ids_logprobs_raw')
    namespace=dict(torch=torch,List=List,Optional=Optional,LogprobStage=SimpleNamespace(DECODE='decode',PREFILL='prefill'))
    exec(compile(ast.Module(body=[function],type_ignores=[]),'upstream_logprob_2473659e7.py','exec'),namespace)
    return namespace['get_token_ids_logprobs_raw']


def main():
    source=(DEST/'upstream_logprob_2473659e7.py').read_text();original=load(source)
    tensor=torch.arange(20,dtype=torch.float32).reshape(4,5)
    arguments=dict(logprobs=tensor,token_ids_logprobs_list=[[1,3],None,[0]],stage='prefill',extend_logprob_pruned_lens_cpu=[1,2,1])
    try:original(**arguments)
    except TypeError as error:failure=dict(type=type(error).__name__,message=str(error))
    else:raise AssertionError('Expected upstream mixed-batch failure did not occur')
    fixed_source=patch_source(source);fixed=load(fixed_source);values,indices=fixed(**arguments)
    # The final requested row must skip BOTH preceding ordinary-request rows.
    assert values==[[[1.,3.]],[],[[15.]]]
    assert indices==[[[1,3]],[],[[0]]]
    only_requested=fixed(tensor[:2],[[1],[2]],'prefill',[1,1])
    assert only_requested==original(tensor[:2],[[1],[2]],'prefill',[1,1])
    assert patch_source(fixed_source)==fixed_source
    (DEST/'patched_upstream_logprob_2473659e7.py').write_text(fixed_source)
    result=dict(at=datetime.now(timezone.utc).isoformat(),device='CPU',source='https://github.com/sgl-project/sglang/blob/2473659e7/python/sglang/srt/layers/utils/logprob.py',
        original_mixed_batch_error=failure,patched_mixed_batch_values=values,
        ordinary_sequences_advance_row_cursor=True,homogeneous_requested_batch_unchanged=True,patch_idempotent=True,
        server_files_modified=False,live_model_requests=0,
        scope='Exact failing helper, synthetic tensor and mixed valid optional request lists. Reproduces the supplied stack; actual failed server batch is not available.')
    (DEST/'cpu_regression.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':main()
