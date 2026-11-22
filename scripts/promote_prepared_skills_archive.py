"""After native full-environment validation, update only unstarted Skills jobs."""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import shutil
import signal
import time

from harbor.models.job.config import JobConfig
from scripts.run_v83_skillsbench import ROOT,MANIFEST,SOURCE,save
from scripts.run_tb21_v79_sampling import alive

OUTPUT=ROOT/'artifacts/skills_prepared_archive_transport_20261011.json'


def main():
    if OUTPUT.exists():print(json.dumps(dict(record=str(OUTPUT),status='already_recorded')));return
    native=json.loads((ROOT/'artifacts/skills_archive_environment_native_20261011.json').read_text())
    assert native.get('passed') and native.get('skills_installed')
    for name in ['skills_public_archive_import_canary_20261011.json','skills_public_archive_containerd_probe_20261011.json']:
        assert json.loads((ROOT/'artifacts'/name).read_text()).get('isolated_container_probe_passed')
    shutil.copyfile(ROOT/'power_agent/skillsbench_archive_environment.py',SOURCE/'power_agent/skillsbench_archive_environment.py')
    shutil.copyfile(ROOT/'scripts/prepare_skills_public_image_archive.py',SOURCE/'scripts/prepare_skills_public_image_archive.py')
    m=json.loads(MANIFEST.read_text());pid=m.get('scheduler_pid')
    if alive(pid,b'scripts.run_v83_skillsbench'):
        os.kill(pid,signal.SIGTERM)
        while alive(pid,b'scripts.run_v83_skillsbench'):time.sleep(.1)
    m=json.loads(MANIFEST.read_text());changed=[]
    backup=ROOT/'artifacts/skills_archive_transport_original_configs_20261011';backup.mkdir(exist_ok=True)
    for c in m['cells']:
        if c['status']!='prepared' or c.get('pid') is not None or Path(c['job']).exists():continue
        p=Path(c['config']);cfg=json.loads(p.read_text());previous=cfg['environment']['import_path']
        shutil.copyfile(p,backup/p.name)
        cfg['environment']['import_path']='power_agent.skillsbench_archive_environment:SkillsBenchArchiveEnvironment'
        cfg['environment']['kwargs'].update(image_archive_cache=str(ROOT/'artifacts/skills_public_image_cache_20261011'),
            image_archive_proxy='http://127.0.0.1:7897')
        JobConfig.model_validate(cfg);p.write_text(json.dumps(cfg,indent=2)+'\n')
        c['preparation_transport']='unchanged_public_archive_via_SDK_OSS'
        c['previous_preparation_transport']=previous
        changed.append(dict(task=c['task'],host=c['host'],config=str(p),original_config=str(backup/p.name)))
    m['archive_transport_for_prepared_added_at']=datetime.now(timezone.utc).isoformat();save(m)
    out=dict(at=datetime.now(timezone.utc).isoformat(),changed=changed,changed_prepared_tasks=len(changed),
        actor_method_changed=False,agent_and_verifier_timeouts_changed=False,base_trials_added=0,
        task_images_modified=False,live_jobs_stopped=False,new_actor_trials=0,
        scope='Only prepared cells without a process or job directory. Official published image config and layers unchanged; transport through local cache and SDK OSS, native Docker load. Original local-build images retain their build path. Existing running preparation jobs unchanged.')
    OUTPUT.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k!='changed'}),flush=True)


if __name__=='__main__':main()
