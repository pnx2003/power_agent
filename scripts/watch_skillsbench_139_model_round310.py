"""Admit the authorized Qwen endpoint once native sampling is available."""
import argparse
import json
import os
import time
from pathlib import Path
import httpx

for _key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY'):
    os.environ.pop(_key,None)

parser=argparse.ArgumentParser()
parser.add_argument('--host',default='109.22.128.139')
parser.add_argument('--state-file',type=Path,default=Path('/cpfs01/pnx/power_agent/artifacts/skillsbench_official_round310_20261019/host139/model_readiness.json'))
args=parser.parse_args()
args.state_file.parent.mkdir(parents=True,exist_ok=True)
validated=set()
with httpx.Client(trust_env=False,timeout=8) as client:
    while True:
        state=dict(phase='waiting_for_model',checked_at_epoch=time.time(),host=args.host)
        for port in (18600,18610):
            backend=f'http://{args.host}:{port}'
            try:
                r=client.get(backend+'/model_info');r.raise_for_status();info=r.json()
                if Path(info.get('model_path','')).name.lower()!='qwen3.5-35b-a3b':
                    state['reason']='Model identity does not match Qwen3.5-35B-A3B';continue
                if not info.get('has_image_understanding'):
                    state['reason']='Image support is required by the current tasks';continue
                r=client.get(backend+'/server_info');r.raise_for_status()
                server=r.json()
                context=server.get('context_length') or server.get('server_args',{}).get('context_length')
                if not context and server.get('max_req_input_len',0)>=262138:context=262144
                if not context or context<262144:
                    state['reason']='Waiting for the same 262144-token context capacity';continue
                if backend not in validated:
                    r=client.post(backend+'/generate',json=dict(text='Hello',sampling_params=dict(temperature=.6,top_p=.95,top_k=20,presence_penalty=.5,max_new_tokens=1),return_logprob=True,return_output_ids=True),timeout=90)
                    r.raise_for_status();meta=r.json().get('meta_info',{})
                    if not meta.get('output_token_logprobs'):
                        state['reason']='Native token log probabilities unavailable';continue
                    validated.add(backend)
                state.update(phase='ready',backend=backend,model=info['model_path'],context_length=context,checked_at_epoch=time.time())
                break
            except (httpx.HTTPError,ValueError) as exc:
                validated.discard(backend)
                state['reason']=type(exc).__name__
        temporary=args.state_file.with_suffix('.tmp');temporary.write_text(json.dumps(state,indent=2));temporary.replace(args.state_file)
        time.sleep(60)
