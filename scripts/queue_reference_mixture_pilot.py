"""Add eight verified, frozen reference-mixture trials to existing host slots."""
import json
import os
import shutil
import signal
from datetime import datetime,timezone
from pathlib import Path

from harbor.models.job.config import JobConfig
from scripts.run_research_expanded_boundary import ROOT,MANIFEST,MARKER,save
from scripts.run_tb21_v79_sampling import alive

SOURCE=ROOT/'artifacts/research_reference_mixture_v3_source_20261011'
ADDITION=ROOT/'artifacts/research_reference_mixture_v3_queue_20261011.json'


def main():
    if ADDITION.exists():
        print(json.dumps(dict(queue=str(ADDITION),status='already_recorded')));return
    preflight=json.loads((ROOT/'artifacts/base_reference_native_preflight_20261011.json').read_text())
    assert preflight['passed']
    assert all(r['critic_requests']==1 and r['selected_reuses_original_reasoning'] for r in preflight['probes'])
    math_check=json.loads((ROOT/'artifacts/reference_mixture_action_mh_math_20261011.json').read_text())
    assert math_check['kernels']>=2560
    assert '16 passed' in (ROOT/'logs/reference_actor_tests_20261011.log').read_text()
    for directory in ('power_agent','scripts'):
        shutil.copytree(ROOT/directory,SOURCE/directory,
            ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copyfile(ROOT/'artifacts/research_action_boundary_v2_source_20261011/compiled_training_experience.json',
                    SOURCE/'compiled_training_experience.json')
    m=json.loads(MANIFEST.read_text());cells=[]
    for host in (153,161):
        for task in ('query-optimize','filter-js-from-html'):
            template=next(c for c in m['cells'] if c['host']==host and c['task']==task and c['arm']=='guide')
            for arm in ('reference_value','reference_neutral'):
                cfg=json.loads(Path(template['config']).read_text())
                name=f'research-v3-{arm}-{task}-seed{template["seed"]}-remote{host}-20261011'
                cfg['job_name']=name;actor=cfg['agents'][0]
                actor.update(name=arm,concurrency_group=name,
                    import_path='power_agent.base_reference_action_mh:BaseReferenceActionMH')
                actor['kwargs'].update(public_value_lambda=4. if arm=='reference_value' else 0.,
                    experience_use_guide=False,experience_proposal_weight=.5,
                    reference_anchor_reasoning=True,reference_value_tilt='binary_success_mgf',
                    action_score_timeout_sec=30.,
                    experience_index_path=str(SOURCE/'compiled_training_experience.json'))
                JobConfig.model_validate(cfg)
                path=ROOT/'artifacts'/f'{name}.json';path.write_text(json.dumps(cfg,indent=2)+'\n')
                cells.append(dict(host=host,task=task,arm=arm,seed=template['seed'],
                    agent_timeout_sec=template['agent_timeout_sec'],model_name=template['model_name'],
                    config=str(path),job=str(ROOT/'jobs'/name),log=str(ROOT/'logs'/f'{name}.log'),
                    source_snapshot=str(SOURCE),pid=None,status='prepared'))
    # Change the controller only after all eight configs and the frozen source
    # are concrete. Existing trial processes are never stopped or moved.
    current=json.loads(MANIFEST.read_text())
    if alive(current.get('scheduler_pid'),MARKER):os.kill(current['scheduler_pid'],signal.SIGTERM)
    current=json.loads(MANIFEST.read_text())
    current['cells']=cells+current['cells']
    current['arms']+=['reference_value','reference_neutral']
    current.update(total_trials=len(current['cells']),reference_mixture_added_at=datetime.now(timezone.utc).isoformat())
    save(current)
    addition=dict(created_at=datetime.now(timezone.utc).isoformat(),cells=cells,total_trials=8,
        source_snapshot=str(SOURCE),parent_scheduler_manifest=str(MANIFEST),
        maximum_host_concurrency=4,models=['Qwen3.6-35B-A3B','Qwen3.5-35B-A3B'],
        comparison='Original actor, marginal original/experience proposal mixture, retained reasoning, binary-success exponential moment; neutral arm has identical sampling and scoring with lambda zero.',
        no_new_base_trials=True,hidden_reward_used_online=False,
        mathematical_claim='Conditional protected-domain balance and correct binary terminal-reward moment under an oracle base-continuation probability. Native critic is a proxy, not a verified oracle.',
        interpretation='Two development tasks and one seed per model; no held-out benefit claim.')
    ADDITION.write_text(json.dumps(addition,indent=2)+'\n')
    print(json.dumps(dict(queue=str(ADDITION),added_trials=8,new_design_slots=current['total_trials'],source=str(SOURCE))))


if __name__=='__main__':main()
