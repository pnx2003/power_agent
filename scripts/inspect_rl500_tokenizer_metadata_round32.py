"""One bounded metadata/tokenizer read; no weights, package installs or GPU."""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import urllib.request

OUT=Path('/cpfs01/pnx/power_agent/artifacts/RL500_same_context_metadata_preparation_round32_20261012')
LIMIT=32*1024*1024
SPECS=[
    ('rl500_tokenizer.json','https://huggingface.co/allenai/tmax-9b/resolve/step_500/tokenizer.json',21*1024*1024),
    ('initial_vocab.json','https://huggingface.co/hamishivi/Qwen3.5-9B/resolve/main/vocab.json',7*1024*1024),
    ('initial_merges.txt','https://huggingface.co/hamishivi/Qwen3.5-9B/resolve/main/merges.txt',4*1024*1024),
    ('rl500_config.json','https://huggingface.co/allenai/tmax-9b/resolve/step_500/config.json',65536),
    ('rl500_generation_config.json','https://huggingface.co/allenai/tmax-9b/resolve/step_500/generation_config.json',65536),
    ('rl500_tokenizer_config.json','https://huggingface.co/allenai/tmax-9b/resolve/step_500/tokenizer_config.json',65536),
    ('rl500_chat_template.jinja','https://huggingface.co/allenai/tmax-9b/resolve/step_500/chat_template.jinja',65536),
    ('rl500_README.md','https://huggingface.co/allenai/tmax-9b/resolve/step_500/README.md',262144),
    ('initial_config.json','https://huggingface.co/hamishivi/Qwen3.5-9B/resolve/main/config.json',65536),
    ('initial_tokenizer_config.json','https://huggingface.co/hamishivi/Qwen3.5-9B/resolve/main/tokenizer_config.json',65536),
    ('initial_chat_template.jinja','https://huggingface.co/hamishivi/Qwen3.5-9B/resolve/main/chat_template.jinja',65536),
    ('initial_README.md','https://huggingface.co/hamishivi/Qwen3.5-9B/resolve/main/README.md',262144),
    ('initial_model_index.json','https://huggingface.co/hamishivi/Qwen3.5-9B/resolve/main/model.safetensors.index.json',262144),
]


def stamp():return datetime.now(timezone.utc).isoformat()


def main():
    for key in('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy'):os.environ.pop(key,None)
    OUT.mkdir(exist_ok=True)
    if(OUT/'launch_once.json').exists():raise RuntimeError('Metadata read already attempted; no retry')
    plan=dict(at=stamp(),maximum_metadata_bytes=LIMIT,weights_or_packages_downloaded=False,
              neural_CPU_GPU_forward_calls=0,automatic_retry=False,files=[dict(file=n,url=u,cap=c)for n,u,c in SPECS])
    (OUT/'launch_once.json').write_text(json.dumps(plan,indent=2)+'\n')
    receipt=dict(pid=os.getpid(),started_at=stamp(),phase='metadata_live',response_bytes=0,files=[],
                 maximum_metadata_bytes=LIMIT,all_six_proxy_variables_unset=True,weights_bytes=0,
                 package_install_calls=0,model_GPU_actor_VM_calls=0,automatic_retry=False)
    def save():receipt['updated_at']=stamp();(OUT/'download_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    save()
    for name,url,cap in SPECS:
        item=dict(file=name,url=url,started_at=stamp(),bytes=0)
        receipt['files'].append(item);save()
        try:
            request=urllib.request.Request(url,headers={'Accept-Encoding':'identity'})
            with urllib.request.urlopen(request,timeout=90)as response:
                remaining=LIMIT-receipt['response_bytes'];length=response.headers.get('Content-Length')
                if length and int(length)>min(remaining,cap):raise ValueError('Metadata length exceeds authorized remaining cap')
                body=response.read(min(remaining,cap))
                item['bytes']=len(body);receipt['response_bytes']+=len(body)
                if length and len(body)!=int(length):raise ValueError('Incomplete declared metadata response; no retry')
                if not length and len(body)==min(remaining,cap):raise ValueError('Response exhausted bound; no unbounded fallback')
                item['http_status']=response.status
            (OUT/name).write_bytes(body);item['saved']=True
        except Exception as error:
            # Never print redirected signed links or opaque metadata identifiers.
            item['error_type']=type(error).__name__;item['saved']=False
        item['ended_at']=stamp();save()
        print(json.dumps(dict(file=name,bytes=item['bytes'],saved=item.get('saved'),error_type=item.get('error_type'))),flush=True)
        if not item.get('saved'):break
    receipt.update(phase='metadata_terminal',ended_at=stamp(),complete=len(receipt['files'])==len(SPECS)
                   and all(r.get('saved')for r in receipt['files']))
    save();print(json.dumps(dict(receipt=str(OUT/'download_receipt.json'),response_bytes=receipt['response_bytes'],complete=receipt['complete'])),flush=True)


if __name__=='__main__':main()
