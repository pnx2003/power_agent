"""Local GPU1 frozen encoder/selector, with explicit latency and usage records.

Unix socket keeps the Harbor Python without Torch separate from local inference.
No actor endpoint, training labels, optimizer, or heldout directory is opened.
"""
import argparse
import json
import os
import socketserver
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path('/cpfs01/pnx/power_agent')
DEFAULT_WEIGHTS=ROOT/'artifacts/initial_head_potential_selector_frozen_round25_20261012'
DEFAULT_SOCKET=Path('/tmp/power-agent-initial-head-potential-round26.sock')
DEFAULT_OUT=ROOT/'artifacts/initial_head_potential_service_round26_20261012'


def candidate_text(messages,prompt,head):
    context=json.dumps(dict(root_messages=messages,root_prompt=prompt),ensure_ascii=False)
    candidate=json.dumps(dict(reasoning_content=head.get('reasoning_content'),
                             content=head.get('content')),ensure_ascii=False)
    return 'Public task and initial context:\n'+context[:12000]+ \
        '\nCandidate assistant response before tool execution:\n'+candidate[:16000]


class FrozenScorer:
    def __init__(self,weights,out):
        import numpy as np
        import torch
        from transformers import AutoModel,AutoTokenizer
        if os.environ.get('CUDA_VISIBLE_DEVICES')!='1':
            raise RuntimeError('Use physical GPU1; existing RRM remains on GPU0')
        self.np,self.torch,self.out=np,torch,out
        self.spec=json.loads((weights/'manifest.json').read_text())
        self.theta={r['model']:np.load(ROOT/r['coefficients']) for r in self.spec['models']}
        started=time.perf_counter()
        self.tokenizer=AutoTokenizer.from_pretrained(self.spec['representation_model'],
            local_files_only=True,padding_side='left',truncation_side='right')
        self.model=AutoModel.from_pretrained(self.spec['representation_model'],
            local_files_only=True,torch_dtype=torch.bfloat16,
            attn_implementation='sdpa').to('cuda:0').eval()
        self.model.requires_grad_(False)
        self.record=dict(at=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),
            phase='ready',physical_gpu=1,weights=str(weights/'manifest.json'),
            model=self.spec['representation_model'],representation_configuration=self.spec['representation_configuration'],
            load_seconds=time.perf_counter()-started,model_weights_trainable=False,
            actor_calls=0,actor_endpoint_calls=0,labels_or_heldout_sources_opened=False,
            requests=0,total_inference_seconds=0.,total_requested_text_tokens=0,
            returned_decode_tokens=0,USD_or_VM_cost=None)
        self.save()

    def save(self):
        self.record['updated_at']=datetime.now(timezone.utc).isoformat()
        (self.out/'manifest.json').write_text(json.dumps(self.record,indent=2)+'\n')

    def score(self,payload):
        started=time.perf_counter()
        prior=payload['model'].removeprefix('openai/')
        theta=self.theta[prior]
        if payload['total_token_limit']!=8192 or len(payload['heads'])!=2:
            raise ValueError('Frozen scorer supports exactly two initial heads at L8192')
        texts=[candidate_text(payload['root_messages'],payload['root_prompt'],h) for h in payload['heads']]
        lengths=[len(x)for x in self.tokenizer(texts,padding=False,truncation=False)['input_ids']]
        batch=self.tokenizer(texts,padding=True,truncation=True,max_length=8192,
                             return_tensors='pt').to('cuda:0')
        with self.torch.inference_mode():
            raw=self.model(**batch,use_cache=False)
            vectors=self.torch.nn.functional.normalize(raw.last_hidden_state[:,-1].float(),p=2,dim=1).cpu().numpy()
        own=self.np.stack([self.np.concatenate([v,[h['paid_returned_tokens']/8192]])
                           for v,h in zip(vectors,payload['heads'])])
        potentials=own@theta
        elapsed=time.perf_counter()-started
        result=dict(potentials=potentials.tolist(),secondary_minus_primary=float(potentials[1]-potentials[0]),
            returned_tokens=0,encoder_seconds=elapsed,encoder_raw_token_lengths=lengths,
            encoder_truncated_texts=sum(n>8192 for n in lengths),
            encoder_cuda_peak_allocated_bytes=self.torch.cuda.max_memory_allocated(),
            model=prior,weights=self.record['weights'],temperature_tuned=False,
            score_scope='Frozen initial raw-head potential only; success calibration unproved')
        self.record['requests']+=1
        self.record['total_inference_seconds']+=elapsed
        self.record['total_requested_text_tokens']+=sum(lengths)
        self.record['cuda_peak_allocated_bytes']=result['encoder_cuda_peak_allocated_bytes']
        self.save()
        with (self.out/'requests.jsonl').open('a')as log:
            log.write(json.dumps(dict(at=datetime.now(timezone.utc).isoformat(),request_id=payload.get('request_id'),**result))+'\n')
        return result


def serve(weights,socket_path,out):
    for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy'):
        os.environ.pop(key,None)
    out.mkdir(exist_ok=False)
    scorer=FrozenScorer(weights,out)
    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            try:
                result=scorer.score(json.loads(self.rfile.readline()))
            except Exception as error:
                result=dict(error=type(error).__name__+': '+str(error))
            self.wfile.write((json.dumps(result)+'\n').encode())
    # Deliberately serial inference: queue time is included in client latency.
    # Existing socket is not unlinked: it may be a live owned service.
    with socketserver.UnixStreamServer(str(socket_path),Handler)as server:
        scorer.record['socket']=str(socket_path);scorer.save()
        print(json.dumps(dict(phase='ready',pid=os.getpid(),socket=str(socket_path))),flush=True)
        try:server.serve_forever(poll_interval=1)
        finally:socket_path.unlink(missing_ok=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--weights',type=Path,default=DEFAULT_WEIGHTS)
    parser.add_argument('--socket',type=Path,default=DEFAULT_SOCKET)
    parser.add_argument('--output-directory',type=Path,default=DEFAULT_OUT)
    args=parser.parse_args();serve(args.weights,args.socket,args.output_directory)
