"""Promote native-validated verifier directory mapping only to unstarted Skills jobs."""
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

OUTPUT=ROOT/'artifacts/skills_prepared_verifier_mapping_20261011.json'
IMPORT='power_agent.skillsbench_verifier_mapped_environment:SkillsBenchVerifierMappedArchiveEnvironment'


def main():
    if OUTPUT.exists():print(json.dumps(dict(status='already_recorded',record=str(OUTPUT))));return
    native=json.loads((ROOT/'artifacts/skills_verifier_path_native_20261011.json').read_text())
    assert native.get('mapping_native_passed') and native.get('official_tests_collected')
    m=json.loads(MANIFEST.read_text());pid=m.get('scheduler_pid')
    if alive(pid,b'scripts.run_v83_skillsbench'):
        os.kill(pid,signal.SIGTERM)
        while alive(pid,b'scripts.run_v83_skillsbench'):time.sleep(.1)
    shutil.copyfile(ROOT/'power_agent/skillsbench_verifier_mapped_environment.py',SOURCE/'power_agent/skillsbench_verifier_mapped_environment.py')
    shutil.copyfile(ROOT/'scripts/prepare_skills_public_image_archive.py',SOURCE/'scripts/prepare_skills_public_image_archive.py')
    m=json.loads(MANIFEST.read_text());changed=[]
    backup=ROOT/'artifacts/skills_verifier_mapping_original_configs_20261011';backup.mkdir(exist_ok=True)
    for c in m['cells']:
        if c['status']!='prepared' or c.get('pid') is not None or Path(c['job']).exists():continue
        path=Path(c['config']);cfg=json.loads(path.read_text());previous=cfg['environment']['import_path']
        shutil.copyfile(path,backup/path.name)
        cfg['environment']['import_path']=IMPORT
        cfg['environment']['kwargs'].update(image_archive_cache=str(ROOT/'artifacts/skills_public_image_cache_20261011'),image_archive_proxy='http://127.0.0.1:7897')
        JobConfig.model_validate(cfg);path.write_text(json.dumps(cfg,indent=2)+'\n')
        c['verifier_directory_mapping']='/verifier -> /tests; official tests uploaded only by verifier phase'
        changed.append(dict(task=c['task'],host=c['host'],config=str(path),original_config=str(backup/path.name),previous_import=previous))
    m['official_verifier_mapping_for_prepared_at']=datetime.now(timezone.utc).isoformat();save(m)
    out=dict(at=datetime.now(timezone.utc).isoformat(),changed=changed,changed_prepared_tasks=len(changed),actor_method_changed=False,agent_and_verifier_timeouts_changed=False,original_task_count=len(m['cells']),base_trials_added=0,live_actor_or_preparation_jobs_stopped=False,official_test_content_changed=False,hidden_tests_uploaded_during_startup=False,original_rewards_modified=False)
    OUTPUT.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k!='changed'}),flush=True)


if __name__=='__main__':main()
