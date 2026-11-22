"""Freeze delayed acceptance trials and repair pending browser verifier env."""
import json
import os
from pathlib import Path
import shutil
import signal
from datetime import datetime, timezone

from harbor.models.job.config import JobConfig
from scripts.run_research_expanded_boundary import ROOT, MANIFEST, MARKER, save
from scripts.run_tb21_v79_sampling import alive

SOURCE=ROOT/'artifacts/research_delayed_component_v5_source_20261011'
ADDITION=ROOT/'artifacts/research_delayed_component_v5_queue_20261011.json'


def main():
    if ADDITION.exists():
        print(json.dumps(dict(queue=str(ADDITION),status='already_recorded')));return
    native=json.loads((ROOT/'artifacts/delayed_component_native_preflight_20261011.json').read_text())
    audit=json.loads((ROOT/'artifacts/delayed_component_mh_math_20261011.json').read_text())
    browser=json.loads((ROOT/'artifacts/filter_browser_driver_env_probe_20261011.json').read_text())
    assert native['passed'] and {r['host'] for r in native['probes']}=={153,161}
    assert audit['kernels']==2560
    assert '22 passed' in (ROOT/'logs/delayed_component_tests_20261011.log').read_text()
    assert browser['phase']=='completed' and len(browser['rows'])==2
    assert all(json.loads(r['stdout'])['passed'] for r in browser['rows'])
    for directory in ['power_agent','scripts']:
        shutil.copytree(ROOT/directory,SOURCE/directory,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copyfile(ROOT/'artifacts/research_action_boundary_v2_source_20261011/compiled_training_experience.json',SOURCE/'compiled_training_experience.json')
    m=json.loads(MANIFEST.read_text());cells=[]
    for host in [153,161]:
        for task in ['query-optimize','financial-document-processor','nginx-request-logging']:
            template=next(c for c in m['cells'] if c['host']==host and c['task']==task and c['arm']=='guide')
            for arm in ['delayed_value','delayed_neutral']:
                cfg=json.loads(Path(template['config']).read_text())
                name=f'research-v5-{arm}-{task}-seed{template["seed"]}-remote{host}-20261011'
                cfg['job_name']=name;actor=cfg['agents'][0]
                actor.update(name=arm,concurrency_group=name,import_path='power_agent.delayed_component_action_mh:DelayedComponentActionMH')
                actor['kwargs'].update(experience_use_guide=False,experience_proposal_weight=.5,
                    reference_anchor_reasoning=True,reference_value_tilt='binary_success_mgf',
                    public_value_lambda=4. if arm=='delayed_value' else 0.,action_score_timeout_sec=30.,
                    experience_index_path=str(SOURCE/'compiled_training_experience.json'))
                JobConfig.model_validate(cfg)
                path=ROOT/'artifacts'/f'{name}.json';path.write_text(json.dumps(cfg,indent=2)+'\n')
                cells.append(dict(host=host,task=task,arm=arm,seed=template['seed'],
                    agent_timeout_sec=template['agent_timeout_sec'],model_name=template['model_name'],
                    config=str(path),job=str(ROOT/'jobs'/name),log=str(ROOT/'logs'/f'{name}.log'),
                    source_snapshot=str(SOURCE),status='prepared',pid=None,
                    transport_revision='input-logprob1',delayed_acceptance=True))
    current=json.loads(MANIFEST.read_text())
    if alive(current.get('scheduler_pid'),MARKER):os.kill(current['scheduler_pid'],signal.SIGTERM)
    current=json.loads(MANIFEST.read_text())
    current['cells']=cells+current['cells'];current['arms']+=['delayed_value','delayed_neutral']
    current.update(total_trials=len(current['cells']),delayed_component_added_at=datetime.now(timezone.utc).isoformat())
    repaired=[]
    for cell in current['cells']:
        if cell['task']!='filter-js-from-html' or cell['status']!='prepared':continue
        path=Path(cell['config']);cfg=json.loads(path.read_text())
        cfg['verifier']['env']=dict(cfg['verifier'].get('env') or {},
            SE_CHROMEDRIVER='/usr/bin/chromedriver',SE_BROWSER_PATH='/usr/bin/chromium')
        JobConfig.model_validate(cfg);path.write_text(json.dumps(cfg,indent=2)+'\n')
        cell['verifier_environment_revision']='system-browser-driver1';repaired.append(str(path))
    save(current)
    out=dict(created_at=datetime.now(timezone.utc).isoformat(),total_trials=12,cells=cells,
        source_snapshot=str(SOURCE),parent_manifest=str(MANIFEST),no_new_base_trials=True,
        max_host_concurrency=4,hidden_reward_used_online=False,
        official_agent_timeouts=True,primary_reply_cap=80000,returned_output_cap=131072,
        repaired_pending_html_verifier_configs=repaired,live_verifier_configs_changed=False,
        claim='Reciprocal delayed acceptance preserves p0 H; memory cross scores follow stage-one acceptance only.',
        interpretation='Three development tasks on each of two model hosts. Same-host guide and historical '
            'bases reused. V4 has different hosts/seeds; no direct v4/v5 or held-out gain claim.')
    ADDITION.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(dict(queue=str(ADDITION),added_trials=12,pending_html_verifier_repairs=len(repaired),design_slots=current['total_trials'])))


if __name__=='__main__':main()
