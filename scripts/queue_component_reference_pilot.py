"""Freeze and queue twelve component-kernel trials using existing baselines."""
import json
import os
from pathlib import Path
import shutil
import signal
from datetime import datetime, timezone

from harbor.models.job.config import JobConfig
from scripts.run_research_expanded_boundary import ROOT,MANIFEST,MARKER,save
from scripts.run_tb21_v79_sampling import alive

SOURCE=ROOT/'artifacts/research_component_reference_v4_source_20261011'
ADDITION=ROOT/'artifacts/research_component_reference_v4_queue_20261011.json'


def main():
    if ADDITION.exists():
        print(json.dumps(dict(queue=str(ADDITION),status='already_recorded')));return
    native=json.loads((ROOT/'artifacts/component_reference_native_preflight_20261011.json').read_text())
    audit=json.loads((ROOT/'artifacts/component_reference_mh_math_20261011.json').read_text())
    assert native['passed'] and {r['host'] for r in native['probes']}=={148,157}
    assert all(r['density_requests']==4 and r['critic_requests']==1 for r in native['probes'])
    assert audit['kernels']==2560
    assert '20 passed' in (ROOT/'logs/component_reference_tests_20261011.log').read_text()
    for directory in ['power_agent','scripts']:
        shutil.copytree(ROOT/directory,SOURCE/directory,
            ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copyfile(ROOT/'artifacts/research_action_boundary_v2_source_20261011/compiled_training_experience.json',SOURCE/'compiled_training_experience.json')
    manifest=json.loads(MANIFEST.read_text());cells=[]
    for host in [148,157]:
        for task in ['query-optimize','financial-document-processor','nginx-request-logging']:
            template=next(c for c in manifest['cells'] if c['host']==host and c['task']==task and c['arm']=='guide')
            for arm in ['component_value','component_neutral']:
                cfg=json.loads(Path(template['config']).read_text())
                name=f'research-v4-{arm}-{task}-seed{template["seed"]}-remote{host}-20261011'
                cfg['job_name']=name;actor=cfg['agents'][0]
                actor.update(name=arm,concurrency_group=name,
                    import_path='power_agent.component_reference_action_mh:ComponentReferenceActionMH')
                actor['kwargs'].update(experience_use_guide=False,experience_proposal_weight=.5,
                    reference_anchor_reasoning=True,reference_value_tilt='binary_success_mgf',
                    public_value_lambda=4. if arm=='component_value' else 0.,action_score_timeout_sec=30.,
                    experience_index_path=str(SOURCE/'compiled_training_experience.json'))
                JobConfig.model_validate(cfg)
                path=ROOT/'artifacts'/f'{name}.json';path.write_text(json.dumps(cfg,indent=2)+'\n')
                cells.append(dict(host=host,task=task,arm=arm,seed=template['seed'],
                    agent_timeout_sec=template['agent_timeout_sec'],model_name=template['model_name'],
                    config=str(path),job=str(ROOT/'jobs'/name),log=str(ROOT/'logs'/f'{name}.log'),
                    source_snapshot=str(SOURCE),status='prepared',pid=None))
    current=json.loads(MANIFEST.read_text())
    if alive(current.get('scheduler_pid'),MARKER):os.kill(current['scheduler_pid'],signal.SIGTERM)
    current=json.loads(MANIFEST.read_text())
    current['cells']=cells+current['cells'];current['arms']+=['component_value','component_neutral']
    current.update(total_trials=len(current['cells']),component_reference_added_at=datetime.now(timezone.utc).isoformat())
    save(current)
    out=dict(created_at=datetime.now(timezone.utc).isoformat(),total_trials=len(cells),cells=cells,
        source_snapshot=str(SOURCE),parent_manifest=str(MANIFEST),no_new_base_trials=True,
        max_host_concurrency=4,hidden_reward_used_online=False,
        official_agent_timeouts=True,primary_reply_cap=80000,returned_output_cap=131072,
        omitted_task='filter-js-from-html until browser verifier integrity is resolved',
        claim='Original reference and binary-success tilt; component-mixture MH preserves '
            'the same conditional target as marginal-mixture MH, with cross scores only '
            'on the memory branch. One-token prefill score output is explicitly charged.',
        interpretation='Three development tasks across two hosts, one seed each. '
            'Protocol revision is recorded; no held-out or cost-normalized gain claim.')
    ADDITION.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(dict(queue=str(ADDITION),added_trials=len(cells),design_slots=current['total_trials'])))


if __name__=='__main__':main()
