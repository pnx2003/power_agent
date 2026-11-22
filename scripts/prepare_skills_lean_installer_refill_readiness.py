"""Prepare a reviewable future original Lean config only after complete native proof."""
from datetime import datetime,timezone
import json
from pathlib import Path
import shutil
import time
from harbor.models.job.config import JobConfig
from scripts.run_tb21_v79_sampling import alive
from scripts.analyze_v68_results import result_metadata

ROOT=Path('/cpfs01/pnx/power_agent')
PROOF=ROOT/'artifacts/skills_lean_installer_transport_native_proof_20261012.json'
OUT=ROOT/'artifacts/skills_lean_round25_installer_transport_refill_readiness_20261012.json'


def main():
    deadline=time.monotonic()+7500
    while True:
        evidence=json.loads(PROOF.read_text())
        if evidence.get('cleanup_complete'):break
        if time.monotonic()>deadline:
            OUT.write_text(json.dumps({'passed':False,'reason':'Observation expired; native process left untouched, noactorconfigpromotion.'},indent=2)+'\n');return
        time.sleep(30)
    report=dict(at=datetime.now(timezone.utc).isoformat(),passed=False,proof=str(PROOF),native_passed=evidence.get('passed'),cleanup_complete=evidence.get('cleanup_complete'),manifest_modified=False,actor_calls=0,model_calls=0,VM_calls=0,future_task='lean4-proof',explicit_future_transport_once_only=True)
    if not evidence.get('passed'):
        report['reason']='Native full original proof failed; nofutureactorconfigready.'
        OUT.write_text(json.dumps(report,indent=2)+'\n');return
    manifest=json.loads((ROOT/'artifacts/v83_skillsbench_launch_20261011.json').read_text())
    cell=next(c for c in manifest['cells'] if c['task']=='lean4-proof')
    assert cell['status']=='finished' and not alive(cell.get('pid'))
    old=next(Path(cell['job']).glob('*/result.json'));result=result_metadata(old)
    assert result['reward'] is None and result['agent_execution'] is None and not(result['n_input_tokens'] or result['n_output_tokens'])
    assert 'Original Lean build with cached public toolchain failed' in result['exception']['exception_message'] and 'elan/releases/' in result['exception']['exception_message']
    base=Path(cell['source_snapshot']);target=ROOT/'artifacts/v83_skills_lean_installer_transport_source_20261012'
    if not target.exists():shutil.copytree(base,target,ignore=shutil.ignore_patterns('__pycache__','*.log'))
    for name in ['power_agent/skillsbench_lean_installer_transport_environment.py','scripts/prepare_skills_original_elan.py']:
        shutil.copyfile(ROOT/name,target/name)
    policies=list((base/'power_agent').glob('*.py'))
    assert all(p.read_bytes()==(target/'power_agent'/p.name).read_bytes() for p in policies)
    assert (base/'compiled_skillsbench_experience.json').read_bytes()==(target/'compiled_skillsbench_experience.json').read_bytes()
    cfg=json.loads(Path(cell['config']).read_text());original=json.loads(json.dumps(cfg))
    name=cfg['job_name']+'-elan-installer-transport-refill1';cfg['job_name']=name;cfg['agents'][0]['concurrency_group']=name
    cfg['environment']['import_path']='power_agent.skillsbench_lean_installer_transport_environment:SkillsBenchLeanInstallerTransportArchiveEnvironment'
    JobConfig.model_validate(cfg)
    path=ROOT/'artifacts'/(name+'.json');assert not (ROOT/'jobs'/name).exists();path.write_text(json.dumps(cfg,indent=2)+'\n')
    # The actor config changes only its concurrency label; model/seed/guide,
    # per-call and total budgets, controller caps and official clocks stay exact.
    compare=json.loads(json.dumps(cfg));compare['job_name']=original['job_name'];compare['agents'][0]['concurrency_group']=original['agents'][0]['concurrency_group'];compare['environment']['import_path']=original['environment']['import_path']
    assert compare==original
    report.update(passed=True,source_snapshot=str(target),config=str(path),original_config=str(cell['config']),original_host=cell['host'],old_result=str(old),old_raw_reward=result['reward'],old_usage={k:result[k] for k in ['n_input_tokens','n_output_tokens','n_cache_tokens']},original_policy_files_byte_equal=len(policies),original_guide_bytes_equal=True,actor_model_seed_caps_officialtime_task_tests_unchanged=True,queue_or_actor_started=False,production_difference='Original installer RUN-only exact public URL cache; original source script, resolvedelan4.2.4, pinnednightly and library unchanged; wrapper/cache removed before actor.')
    OUT.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:report.get(k) for k in ['at','passed','source_snapshot','config','original_policy_files_byte_equal']}))

if __name__=='__main__':main()
