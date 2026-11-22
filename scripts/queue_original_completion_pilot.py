"""Preserve the original primary/future policy; use experience only for proposals."""
import json
import os
from pathlib import Path
import shutil
import signal
from datetime import datetime, timezone

from harbor.models.job.config import JobConfig
from scripts.run_research_expanded_boundary import ROOT, MANIFEST, MARKER, save
from scripts.run_tb21_v79_sampling import alive

SOURCE=ROOT/'artifacts/research_original_completion_v14_source_20261011'
ADDITION=ROOT/'artifacts/research_original_completion_v14_queue_20261011.json'


def main():
    if ADDITION.exists():
        print(json.dumps(dict(queue=str(ADDITION),status='already_recorded')));return
    native=json.loads((ROOT/'artifacts/original_reference_hard_native_preflight_20261011.json').read_text())
    assert native['passed'] and len(native['probes'])==4
    assert '29 passed' in (ROOT/'logs/original_reference_hard_tests_20261011.log').read_text()
    for directory in ['power_agent','scripts']:
        shutil.copytree(ROOT/directory,SOURCE/directory,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copyfile(ROOT/'artifacts/research_completion_gate_v13_source_20261011/compiled_training_experience.json',
        SOURCE/'compiled_training_experience.json')
    m=json.loads(MANIFEST.read_text())
    templates=[c for c in m['cells'] if c['arm']=='completion_guided_hard']
    assert len(templates)==20
    actual_base=next(c for c in m['cells'] if c['arm']=='base' and c['host']==161
        and c['task']=='financial-document-processor' and c.get('result'))
    assert actual_base['result']['exception'] is None
    cells=[]
    for template in templates:
        arms=['original_completion_hard']
        first_pilot=template['host'] in (153,161) and template['task'] in (
            'query-optimize','financial-document-processor','nginx-request-logging') and template.get('replication') is None
        reuse=first_pilot and template['host']==actual_base['host'] and template['task']==actual_base['task']
        if first_pilot and not reuse:arms.append('original_no_search')
        for arm in arms:
            cfg=json.loads(Path(template['config']).read_text())
            name=f'research-v14-{arm}-{template["task"]}-seed{template["seed"]}-remote{template["host"]}-20261011'
            cfg['job_name']=name;actor=cfg['agents'][0]
            actor.update(name=arm,concurrency_group=name,
                import_path='power_agent.original_reference_hard_transport:OriginalReferenceHardTransport')
            actor['kwargs'].update(experience_index_path=str(SOURCE/'compiled_training_experience.json'),
                experience_use_guide=False,completion_only=True,original_search_enabled=arm!='original_no_search')
            assert actor['kwargs']['llm_kwargs']['max_tokens']==80000
            assert actor['kwargs']['total_token_limit']==131072 and cfg['timeout_multiplier']==1.
            assert actor['override_timeout_sec'] is None
            JobConfig.model_validate(cfg)
            path=ROOT/'artifacts'/f'{name}.json';path.write_text(json.dumps(cfg,indent=2)+'\n')
            cell={k:template[k] for k in ['host','task','seed','agent_timeout_sec','model_name','transport_revision','evaluation_cohort']}
            cell.update(arm=arm,config=str(path),job=str(ROOT/'jobs'/name),log=str(ROOT/'logs'/f'{name}.log'),
                source_snapshot=str(SOURCE),status='prepared',pid=None,
                matched_completion_guided_job=template['job'],matched_guide_job=template['matched_guide_job'],
                reference_policy='original_policy',proposal_policy='experience_guided_full_response',
                gate='primary_task_complete_true',gate_uses_primary_response=True,
                neutral_invariance_claim=False,densities_cancel_claim=False,scoring_inputs_recorded=True)
            if reuse:
                cell.update(existing_original_base_job=actual_base['job'],existing_base_strict_same_source=False,
                    existing_base_scope='Reuse nominal original-policy control; separate actor source, not pooled into the five strict same-source controls.')
            if template.get('replication'):cell['replication']=template['replication']
            cells.append(cell)
    assert sum(c['arm']=='original_completion_hard' for c in cells)==20
    assert sum(c['arm']=='original_no_search' for c in cells)==5
    current=json.loads(MANIFEST.read_text())
    if alive(current.get('scheduler_pid'),MARKER):os.kill(current['scheduler_pid'],signal.SIGTERM)
    current=json.loads(MANIFEST.read_text());current['cells']=cells+current['cells']
    current['arms'].extend(['original_completion_hard','original_no_search'])
    current.update(total_trials=len(current['cells']),original_completion_added_at=datetime.now(timezone.utc).isoformat());save(current)
    out=dict(at=datetime.now(timezone.utc).isoformat(),new_method_actors=20,new_strict_controls=5,cells=cells,
        source_snapshot=str(SOURCE),reused_original_base_job=actual_base['job'],existing_base_strict_same_source=False,
        selection='All twenty pre-registered v13 cells; no filtering by reward. Five necessary new source-matched controls for pilot first seeds; reuse the sixth existing base separately.',
        changed_factor='Original primary and future policy, experience-guided proposal only. Completion gate, hard direction, judge and budgets retained.',
        math_scope='Oracle greedy true-Q improvement permits arbitrary proposals; no Gibbs invariance or density cancellation claim.',
        development_only=True,official_agent_timeouts=True,primary_reply_cap=80000,total_returned_cap=131072)
    ADDITION.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(dict(queue=str(ADDITION),new_trials=25,design_slots=current['total_trials'])))


if __name__=='__main__':main()
