"""One terminal image-pull failure refill with a fresh classic-store VM."""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import shutil
import signal
import time

from harbor.models.job.config import JobConfig
from scripts.analyze_v68_results import result_metadata
from scripts.run_v83_skillsbench import ROOT,MANIFEST,save
from scripts.run_tb21_v79_sampling import alive

ADDITION=ROOT/'artifacts/skills_classic_image_canary_20261011.json'


def main():
    if ADDITION.exists():print(json.dumps(dict(queue=str(ADDITION),status='already_recorded')));return
    manifest=json.loads(MANIFEST.read_text());cell=next(c for c in manifest['cells'] if c['task']=='crystallographic-wyckoff-position-analysis')
    assert not alive(cell.get('pid'))
    result=max((result_metadata(p) for p in Path(cell['job']).glob('*/result.json')),key=lambda r:r['finished_at'] or '')
    assert result['exception']['exception_type']=='AgentBayImagePullTimeout' and result['reward'] is None
    assert result['agent_execution'] is None or result['agent_execution'].get('started_at') is None
    source=Path(manifest['source_snapshot'])
    shutil.copyfile(ROOT/'power_agent/skillsbench_classic_image_environment.py',source/'power_agent/skillsbench_classic_image_environment.py')
    cfg=json.loads(Path(cell['config']).read_text());name=cfg['job_name']+'-classic-image-canary1'
    cfg['job_name']=name;cfg['agents'][0]['concurrency_group']=name
    cfg['agents'][0]['kwargs']['api_base']='http://109.22.128.148:18600/v1'
    cfg['environment']['import_path']='power_agent.skillsbench_classic_image_environment:SkillsBenchClassicImageEnvironment'
    assert cfg['environment']['kwargs']['shared_vm'] is False
    assert cfg['agents'][0]['kwargs']['llm_kwargs']['max_tokens']==65536
    assert cfg['agents'][0]['override_timeout_sec'] is None and cfg['timeout_multiplier']==1.
    JobConfig.model_validate(cfg);path=ROOT/'artifacts'/f'{name}.json';path.write_text(json.dumps(cfg,indent=2)+'\n')
    previous={k:cell[k] for k in ['config','job','log','pid']};previous['result']=result
    scheduler=manifest.get('scheduler_pid')
    if alive(scheduler,b'scripts.run_v83_skillsbench'):
        os.kill(scheduler,signal.SIGTERM)
        while alive(scheduler,b'scripts.run_v83_skillsbench'):time.sleep(.1)
    manifest=json.loads(MANIFEST.read_text());cell=next(c for c in manifest['cells'] if c['task']=='crystallographic-wyckoff-position-analysis')
    cell.setdefault('previous_infrastructure_attempts',[]).append(previous)
    cell.update(host=148,config=str(path),job=str(ROOT/'jobs'/name),log=str(ROOT/'logs'/f'{name}.log'),
        status='prepared',pid=None,classic_image_canary_once=True,
        infrastructure_refill_reason='Docker29.1.3 containerd overlayfs pull stalls; test classic image store on a new VM. Mechanism not yet established.')
    manifest['cells']=[cell]+[c for c in manifest['cells'] if c['task']!=cell['task']];save(manifest)
    out=dict(at=datetime.now(timezone.utc).isoformat(),task=cell['task'],previous=previous,canary=cell,
        actor_source_snapshot=str(source),actor_method_changed=False,actor_and_verifier_timeouts_changed=False,
        response_cap=65536,live_VM_storage_switched=False,new_VM=True,
        host_change='Same Qwen3.6 model on available148; not a strict host matched timing comparison.',
        environment_change='Only canary subclass writes containerd-snapshotter=false and storage-driver=overlay2 at initial daemon setup. Existing environments keep default settings.',
        evidence='Live VM journal reports missing extract snapshots and repeated daemon restarts. Full blob sample unavailable. Docker docs document classic-store configuration; the root cause and successful pull remain unproven.',
        source='https://docs.docker.com/engine/storage/containerd/',
        rollout_gate='Do not bulk refill failed pulls or change pending87 settings until the native canary reaches a usable container.')
    ADDITION.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(dict(queue=str(ADDITION),task=cell['task'],host=148)))


if __name__=='__main__':main()
