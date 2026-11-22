"""Shared physical slots with explicit per-reply budgets for diagnostics."""
from scripts import automation_backfill_gateway_round517 as gateway
JOB=gateway.JOB
if JOB.get('recovery518'):
 from power_agent.automation_recovery_round518 import Adapter
 gateway.host.progress_adapter=Adapter(JOB['automation468'])
original=gateway.core.manager
async def budgeted(client,body,arm,audit):
 cap=int(JOB.get('reply_token_cap',65536))
 body=dict(body,max_completion_tokens=cap,max_tokens=cap)
 return await original(client,body,arm,audit)
gateway.core.manager=budgeted
if __name__=='__main__':
 import uvicorn
 uvicorn.run(gateway.host.gateway.app,host='0.0.0.0',port=JOB['port'],log_level='warning')
