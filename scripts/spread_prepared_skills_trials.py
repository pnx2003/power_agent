"""Move twelve never-started method trials to idle Qwen3.6 hosts."""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import signal
import time

from harbor.models.job.config import JobConfig
from scripts.run_v83_skillsbench import ROOT,MANIFEST as SKILLS,save as save_skills
from scripts.run_research_expanded_boundary import MANIFEST as RESEARCH,MARKER,save as save_research,service
from scripts.run_tb21_v79_sampling import alive

ADDITION=ROOT/'artifacts/skills_prepared_host_spread_20261011.json'


def stop_scheduler(manifest,marker):
    pid=manifest.get('scheduler_pid')
    if alive(pid,marker):
        os.kill(pid,signal.SIGTERM)
        while alive(pid,marker):time.sleep(.1)


def main():
    if ADDITION.exists():print(json.dumps(dict(record=str(ADDITION),status='already_recorded')));return
    models={h:service(h)[0] for h in [153,148,157]}
    assert all(model=='openai/Qwen/Qwen3.6-35B-A3B' for model in models.values())
    research=json.loads(RESEARCH.read_text())
    assert not any(c['arm']=='public_rrm_feedback' and alive(c.get('pid')) for c in research['cells'])
    skills=json.loads(SKILLS.read_text())
    selected=[c for c in skills['cells'] if c['status']=='prepared' and c.get('pid') is None
        and not c.get('previous_infrastructure_attempts') and not Path(c['job']).exists()][:12]
    assert len(selected)==12
    stop_scheduler(skills,b'scripts.run_v83_skillsbench')
    skills=json.loads(SKILLS.read_text());names={c['task'] for c in selected};selected=[c for c in skills['cells'] if c['task'] in names]
    moved=[]
    for index,cell in enumerate(selected):
        assert cell['status']=='prepared' and cell.get('pid') is None and not Path(cell['job']).exists()
        host=[153,148,157][index%3];old={k:cell[k] for k in ['host','config','job','log']}
        cfg=json.loads(Path(cell['config']).read_text());name=cfg['job_name'].replace(f"-remote{cell['host']}-",f'-remote{host}-')
        cfg['job_name']=name;actor=cfg['agents'][0];actor['concurrency_group']=name
        assert actor['model_name']==models[host]
        actor['kwargs']['api_base']=f'http://109.22.128.{host}:18600/v1'
        assert actor['kwargs']['llm_kwargs']['max_tokens']==65536
        assert actor['override_timeout_sec'] is None and cfg['timeout_multiplier']==1.
        assert cfg['environment']['import_path']=='power_agent.skillsbench_environment:SkillsBenchEnvironment'
        JobConfig.model_validate(cfg);path=ROOT/'artifacts'/f'{name}.json';path.write_text(json.dumps(cfg,indent=2)+'\n')
        cell.setdefault('unstarted_affinity_changes',[]).append(old)
        cell.update(host=host,config=str(path),job=str(ROOT/'jobs'/name),log=str(ROOT/'logs'/f'{name}.log'))
        moved.append(dict(task=cell['task'],old=old,new_host=host,new_config=str(path)))
    skills['cells']=selected+[c for c in skills['cells'] if c['task'] not in names]
    skills['extra_Qwen36_hosts']=[153,148,157];save_skills(skills)
    stop_scheduler(research,MARKER);research=json.loads(RESEARCH.read_text())
    for host in [153,148,157]:research['concurrency_by_host'][str(host)]=4
    research.setdefault('concurrency_change_history',[]).append(dict(at=datetime.now(timezone.utc).isoformat(),
        hosts=[153,148,157],research_current=4,skills_actor_limit=4,
        reason='Four research and four Skills slots on each new Qwen3.6 host. Linked TB refills count in both pools, so aggregate actor ceiling remains at most eight. Existing actor processes are not stopped. Qwen3.5 retains its research limit.'))
    save_research(research)
    out=dict(at=datetime.now(timezone.utc).isoformat(),moved=moved,new_trials=0,base_trials=0,
        moved_never_started_method_trials=12,model='Qwen3.6-35B-A3B',
        actor_method_changed=False,actor_and_verifier_timeouts_changed=False,response_cap=65536,
        storage_canary_promoted=False,live_trial_processes_stopped=False,
        source_snapshot=skills['source_snapshot'],research_quota_per_Qwen36_host=4,skills_quota_per_host=4,
        scope='Scheduling only: exact existing actor configuration except API host and job identity; four prepared tasks per new Qwen3.6 host. Historical model/time/cap preserved; hostname and hardware timing are not controlled experimental couplings.')
    ADDITION.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k!='moved'}),flush=True)


if __name__=='__main__':main()
