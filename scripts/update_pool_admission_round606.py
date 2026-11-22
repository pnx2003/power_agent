"""Match unified-endpoint admission to the number of healthy physical replicas."""
import json,time
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');P=R/'artifacts/qwen35_evidence_priority_round593_20261114';CONFIG=R/'artifacts/progress_confirmation_round375_20261025/supplement_priority_round381.json'
def main():
 while True:
  pool=json.loads((P/'pool/status.json').read_text());ready=sum(x.get('ready',False) for x in pool['nodes'].values());capacity=max(1,ready*12)
  if time.time()-pool['at']<90:
   config=json.loads(CONFIG.read_text())
   if config.get('endpoint_caps',{}).get('127.0.0.1:18623')!=capacity:
    config.setdefault('endpoint_caps',{})['127.0.0.1:18623']=capacity
    config['pooled_endpoint_capacity606']=dict(at=time.time(),ready_machines=ready,ready_machine_capacity=capacity,physical_per_machine_cap=12)
    tmp=CONFIG.with_suffix('.tmp606');tmp.write_text(json.dumps(config,indent=2));tmp.replace(CONFIG)
   status=P/'tb_capacity606/admission_capacity.json';status.write_text(json.dumps(dict(at=time.time(),ready_machines=ready,unified_request_cap=capacity,per_machine_cap=12),indent=2))
  time.sleep(10)
if __name__=='__main__':main()
