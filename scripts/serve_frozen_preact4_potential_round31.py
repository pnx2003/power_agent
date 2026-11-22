"""Separate serial GPU2 fourth-PREACTION scorer; no actor/model endpoint calls.

This source is prepared only. Root must decide before a service process launch.
Reads source fit metadata/npz and local encoder weights; no outcome dataset.
"""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import socketserver
import time

from scripts.tmax_fourth_preaction_public_renderer_round31 import (
    sections,input_ids,CAPS,HEADERS,TOTAL_CAP)

ROOT=Path('/cpfs01/pnx/power_agent')
DEFAULT_WEIGHTS=ROOT/'artifacts/verified_RL_preact4_rank_round31_20261012'
DEFAULT_SOCKET=Path('/tmp/power-agent-preaction4-potential-round31.sock')
DEFAULT_OUT=ROOT/'artifacts/preaction4_potential_service_round31_20261012'


def stamp():return datetime.now(timezone.utc).isoformat()


def request_sections(payload):
    required={'instruction','public_history_for_renderer','candidates'}
    if not required<=set(payload)or set(payload)-required-{'request_id'}:
        raise ValueError('Use only instruction/history3/candidates2 plus optional request_id')
    if len(payload['candidates'])!=2:raise ValueError('Exactly two canonical candidate heads required')
    history=payload['public_history_for_renderer']
    if len(history)!=3:raise ValueError('Exactly three actually recorded public exchanges required')
    return [sections(payload['instruction'],history,c['canonical_head']) for c in payload['candidates']]


class FrozenPreactionScorer:
    def __init__(self,weights,out):
        if os.environ.get('CUDA_VISIBLE_DEVICES')!='2':
            raise RuntimeError('Only physicalGPU2; do not touch oldGPU1/GPU0 services')
        fit=json.loads((weights/'fit_manifest.json').read_text())
        if fit.get('phase')!='one_fixed_pair_fit_complete'or fit.get('optimizer_success')is not True:
            raise RuntimeError('Original single R31 source fit must complete successfully')
        protocol=json.loads((weights/'protocol.json').read_text())
        rendering=protocol['rendering']
        if rendering['segment_token_caps']!=CAPS or rendering['headers']!=HEADERS or rendering['total_token_cap']!=TOTAL_CAP:
            raise RuntimeError('Service renderer/caps differ from frozen source training')
        import numpy as np
        import torch
        from transformers import AutoTokenizer,AutoModel
        self.np,self.torch,self.out=np,torch,out
        source=weights/'frozen_verified_pair_ranking_not_deployed.npz'
        theta_bytes=source.read_bytes()
        with(out/'frozen_source_theta.npz').open('xb')as target:target.write(theta_bytes)
        with np.load(out/'frozen_source_theta.npz')as saved:self.theta=saved['theta'].astype(np.float64)
        if self.theta.shape!=(2560,)or not np.isfinite(self.theta).all():
            raise ValueError('Expected original finite R31 theta2560; no temperature/sign adaptation')
        started=time.perf_counter();encoder=protocol['encoder']
        self.tokenizer=AutoTokenizer.from_pretrained(encoder['model'],local_files_only=True,padding_side='left')
        self.model=AutoModel.from_pretrained(encoder['model'],local_files_only=True,
            torch_dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda:0').eval()
        self.model.requires_grad_(False)
        self.record=dict(at=stamp(),pid=os.getpid(),phase='encoder_loaded_not_yet_socket_ready',
            physical_gpu=2,weights=str(source),source_fit_count=fit['fit_count'],
            source_optimizer_success=True,model=encoder['model'],load_seconds=time.perf_counter()-started,
            theta_sign=1,temperature_tuned=False,actor_weights_updated=False,
            actor_use_authorized_by_service=False,provisional_source_ranker=True,
            current_rank_transfer_proved=False,
            attempted_requests=0,completed_requests=0,total_encoder_seconds=0.,
            total_GPU_kernel_seconds=0.,total_requested_encoder_tokens=0,
            labels_or_outcome_dataset_opened=False,actor_API_VM_calls=0,
            returned_decode_tokens=0,local_GPU_USD=None)
        self.save()

    def save(self):
        self.record['updated_at']=stamp()
        (self.out/'manifest.json').write_text(json.dumps(self.record,indent=2)+'\n')

    def score(self,payload):
        started=time.perf_counter();self.record['attempted_requests']+=1
        self.save();request_id=payload.get('request_id')
        with(self.out/'request_attempts.jsonl').open('a')as target:
            target.write(json.dumps(dict(at=stamp(),request_id=request_id,stage='received',
                attempt=self.record['attempted_requests']))+'\n')
        public=request_sections(payload);token_started=time.perf_counter()
        entries=[];stats=[];exact=[]
        for item in public:
            ids,statistics=input_ids(self.tokenizer,item)
            entries.append(dict(input_ids=ids,attention_mask=[1]*len(ids)))
            exact.append(ids);stats.append(statistics)
        CPU_tokenization_seconds=time.perf_counter()-token_started
        batch=self.tokenizer.pad(entries,padding=True,return_tensors='pt').to('cuda:0')
        event_start=self.torch.cuda.Event(enable_timing=True)
        event_end=self.torch.cuda.Event(enable_timing=True)
        event_start.record()
        with self.torch.inference_mode():
            hidden=self.model(**batch,use_cache=False).last_hidden_state
            embedded=self.torch.nn.functional.normalize(hidden[:,-1].float(),p=2,dim=1)
        event_end.record();event_end.synchronize()
        GPU_seconds=event_start.elapsed_time(event_end)/1000
        vectors=embedded.cpu().numpy().astype(self.np.float64)
        potentials=vectors@self.theta
        elapsed=time.perf_counter()-started
        result=dict(potentials=potentials.tolist(),secondary_minus_primary=float(potentials[1]-potentials[0]),
            returned_tokens=0,encoder_seconds=elapsed,GPU_encoder_kernel_seconds=GPU_seconds,
            CPU_tokenization_seconds=CPU_tokenization_seconds,encoder_token_lengths=list(map(len,exact)),
            truncation=stats,physical_gpu=2,theta_sign=1,temperature_tuned=False,
            source_theta=str(self.out/'frozen_source_theta.npz'),
            encoder_cuda_peak_allocated_bytes=self.torch.cuda.max_memory_allocated(),
            score_scope='Frozen historical fourth PREACTION potential; current rank/value/fairgain unproved',
            local_GPU_USD=None)
        self.record['completed_requests']+=1
        self.record['total_encoder_seconds']+=elapsed
        self.record['total_GPU_kernel_seconds']+=GPU_seconds
        self.record['total_requested_encoder_tokens']+=sum(map(len,exact))
        self.save()
        with(self.out/'requests.jsonl').open('a')as target:
            target.write(json.dumps(dict(at=stamp(),request_id=request_id,**result))+'\n')
        return result


def serve(weights,socket_path,out):
    for key in('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy'):os.environ.pop(key,None)
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    if socket_path.exists():raise RuntimeError('Socket exists; never unlink another live owner')
    out.mkdir(exist_ok=False)
    scorer=FrozenPreactionScorer(weights,out)
    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            try:result=scorer.score(json.loads(self.rfile.readline()))
            except Exception as error:
                result=dict(error=type(error).__name__+': '+str(error))
                with(out/'request_errors.jsonl').open('a')as target:
                    target.write(json.dumps(dict(at=stamp(),**result))+'\n')
            try:self.wfile.write((json.dumps(result)+'\n').encode())
            except(BrokenPipeError,ConnectionResetError):
                # Computed result/usage already retained independently.
                with(out/'client_delivery_failed.jsonl').open('a')as target:
                    target.write(json.dumps(dict(at=stamp(),completed_usage_retained=True))+'\n')
    with socketserver.UnixStreamServer(str(socket_path),Handler)as server:
        scorer.record.update(socket=str(socket_path),phase='ready');scorer.save()
        print(json.dumps(dict(phase='ready',pid=os.getpid(),physical_gpu=2,socket=str(socket_path))),flush=True)
        try:server.serve_forever(poll_interval=1)
        finally:
            scorer.record.update(phase='server_stopped',stopped_at=stamp());scorer.save()
            socket_path.unlink(missing_ok=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--weights',type=Path,default=DEFAULT_WEIGHTS)
    parser.add_argument('--socket',type=Path,default=DEFAULT_SOCKET)
    parser.add_argument('--output-directory',type=Path,default=DEFAULT_OUT)
    args=parser.parse_args();serve(args.weights,args.socket,args.output_directory)
