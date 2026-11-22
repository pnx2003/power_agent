"""Maintain the existing local Qwen service across model-worker exits."""
import json,os,sys
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent');sys.path.insert(0,str(R))
from scripts.dlc_service_supervisor_round354 import ServiceSupervisor
D=R/'artifacts/qwen35_latest_transfer_round578_20261112';T=R/'artifacts/qwen35_evidence_priority_round593_20261114/environment_repair607/local_service609'
for k in list(os.environ):
 if k.lower() in ('http_proxy','https_proxy','all_proxy'):os.environ.pop(k)
lib=R/'.runtime/cudnn916/nvidia/cudnn/lib'
os.environ['LD_PRELOAD']=str(lib/'libcudnn.so.9')+(':'+os.environ['LD_PRELOAD'] if os.environ.get('LD_PRELOAD') else '')
os.environ['LD_LIBRARY_PATH']=str(lib)+(':'+os.environ['LD_LIBRARY_PATH'] if os.environ.get('LD_LIBRARY_PATH') else '')
command=json.loads((D/'model_launch.json').read_text())['command']
command=[x for x in command if not x.startswith('SGLANG_DISABLE_CUDNN_CHECK=')]
if '--log-level' not in command:command+=['--log-level','warning']
service=ServiceSupervisor(command,['/bin/true'],T,'http://127.0.0.1:18612',restart_delay=30)
service.evaluation_attempted=True
service.run()
