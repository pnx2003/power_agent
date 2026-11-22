"""Resume original serial Sentry streams on actual live Qwen3.5 endpoints."""
from pathlib import Path
from scripts import sentry_gateway_round400 as host
from power_agent import qwen_request_balance_round506 as balance
balance.E={str(i):e for i,e in enumerate(['http://109.22.128.141:18600','http://109.22.128.168:18600','http://109.22.128.147:18600'])}
balance.S=Path('/cpfs01/pnx/power_agent/artifacts/qwen35_matched_skills_round514_20261105/request_slots')
physical=host.original_physical
async def shared(client,path,payload,audit):return await balance.bounded(physical,host.transport,client,path,payload,audit)
host.original_physical=shared;host.core.physical=shared
host.transport.ready_backends=lambda:list(balance.E.values())
if __name__=='__main__':
 import uvicorn
 uvicorn.run(host.gateway.app,host='0.0.0.0',port=host.JOB['port'],log_level='warning')
