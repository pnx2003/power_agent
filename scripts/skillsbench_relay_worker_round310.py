import asyncio,json,argparse,os
from pathlib import Path
import httpx
ROOT=Path('/cpfs01/pnx/power_agent');D=Path(os.environ.get('SKILLSBENCH_RUN_DIR',str(ROOT/'artifacts/skillsbench_official_round310_20261019')))
parser=argparse.ArgumentParser();parser.add_argument('--config',type=Path,default=D/'vm_relay_private.json');parser.add_argument('--audit-dir',type=Path);args=parser.parse_args()
if args.audit_dir:args.audit_dir.mkdir(parents=True,exist_ok=True)
async def worker():
    conf=json.loads(args.config.read_text());remote=conf['url'].rstrip('/');headers={'X-Relay-Key':conf['key']}
    async with httpx.AsyncClient(trust_env=False,timeout=25) as relay,httpx.AsyncClient(trust_env=False,timeout=1250) as model:
        while True:
            try:
                request=await relay.get(remote+'/rpc/pull',headers=headers)
                if request.status_code==204:continue
                request.raise_for_status();job=request.json()
                if args.audit_dir:(args.audit_dir/(job['id']+'.request.json')).write_text(json.dumps(job,ensure_ascii=False,indent=2)+'\n')
                if job.get('stream_protocol')==2:
                    from power_agent.skillsbench_stream_relay_round556 import forward
                    await forward(relay,model,remote,headers,job,conf.get('model_gateway','http://127.0.0.1:18810'))
                    continue
                response=await model.post(conf.get('model_gateway','http://127.0.0.1:18810')+job['path'],json=job['body'])
                result=dict(status=response.status_code,body=response.text,content_type=response.headers.get('content-type','application/json'))
                if args.audit_dir:(args.audit_dir/(job['id']+'.response.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
                done=await relay.post(remote+'/rpc/complete/'+job['id'],json=result,headers=headers);done.raise_for_status()
            except Exception as exc:
                with (D/'relay_errors.jsonl').open('a') as stream:stream.write(json.dumps({'type':type(exc).__name__,'error':str(exc).replace(remote,'<private-relay>')[:300]})+'\n')
                await asyncio.sleep(2)
asyncio.run(worker())
