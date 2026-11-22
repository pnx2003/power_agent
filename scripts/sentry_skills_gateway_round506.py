"""Resume the same two serial author streams on live Qwen3.5 services."""
import json
from pathlib import Path
from scripts import sentry_gateway_round400 as host
from power_agent.qwen_request_balance_round506 import bounded
physical=host.original_physical
async def shared(client,path,payload,audit):return await bounded(physical,host.transport,client,path,payload,audit)
host.original_physical=shared;host.core.physical=shared
host.transport.ready_backends=lambda:['http://109.22.117.207:18600','http://109.22.128.141:18600']
Path(host.JOB['folder']).joinpath('resume506_gateway.json').write_text(json.dumps(dict(model=host.core.MODEL,core_file=host.core.__file__,serial_stream=True,playbook=host.JOB['sentry_playbook_path'],host_caps=12)))
if __name__=='__main__':
 import uvicorn
 uvicorn.run(host.gateway.app,host='0.0.0.0',port=host.JOB['port'],log_level='warning')
