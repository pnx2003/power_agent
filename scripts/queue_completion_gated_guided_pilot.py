"""Compare completion-only search with full guided hard search on all fourteen slots."""
import json
import os
from pathlib import Path
import shutil
import signal
from datetime import datetime,timezone

from harbor.models.job.config import JobConfig
from scripts.run_research_expanded_boundary import ROOT,MANIFEST,MARKER,save
from scripts.run_tb21_v79_sampling import alive

SOURCE=ROOT/'artifacts/research_completion_gate_v13_source_20261011'
ADDITION=ROOT/'artifacts/research_completion_gate_v13_queue_20261011.json'


def main():
    if ADDITION.exists():
        print(json.dumps(dict(queue=str(ADDITION),status='already_recorded')));return
    native=json.loads((ROOT/'artifacts/completion_gated_guided_native_preflight_20261011.json').read_text())
    math=json.loads((ROOT/'artifacts/gated_ordinal_improvement_math_20261011.json').read_text())
    assert native['passed'] and math['passed']
    assert {(r['host'],r['completion_gate_open']) for r in native['probes']}=={(153,False),(153,True),(161,False),(161,True)}
    assert '26 passed' in (ROOT/'logs/completion_gated_guided_tests_20261011.log').read_text()
    for directory in ['power_agent','scripts']:
        shutil.copytree(ROOT/directory,SOURCE/directory,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copyfile(ROOT/'artifacts/research_hard_guided_v11_source_20261011/compiled_training_experience.json',
        SOURCE/'compiled_training_experience.json')
    m=json.loads(MANIFEST.read_text())
    templates=[c for c in m['cells'] if c['arm']=='guided_pair_hard'
        and c.get('evaluation_cohort')!='qwen35_second_seed_replication']
    assert len(templates)==14
    cells=[]
    for template in templates:
        cfg=json.loads(Path(template['config']).read_text())
        name=cfg['job_name'].replace('research-v11-guided_pair_hard-','research-v13-completion_guided_hard-')
        cfg['job_name']=name
        actor=cfg['agents'][0]
        actor.update(name='completion_guided_hard',concurrency_group=name,
            import_path='power_agent.completion_gated_guided_transport:CompletionGatedGuidedTransport')
        actor['kwargs']['experience_index_path']=str(SOURCE/'compiled_training_experience.json')
        assert actor['override_timeout_sec'] is None and cfg['timeout_multiplier']==1.
        assert actor['kwargs']['total_token_limit']==131072 and actor['kwargs']['llm_kwargs']['max_tokens']==80000
        JobConfig.model_validate(cfg)
        path=ROOT/'artifacts'/f'{name}.json';path.write_text(json.dumps(cfg,indent=2)+'\n')
        cell={k:template[k] for k in ['host','task','seed','agent_timeout_sec','model_name','transport_revision','evaluation_cohort']}
        cell.update(arm='completion_guided_hard',config=str(path),job=str(ROOT/'jobs'/name),
            log=str(ROOT/'logs'/f'{name}.log'),source_snapshot=str(SOURCE),status='prepared',pid=None,
            matched_full_hard_job=template['job'],matched_guide_job=template['matched_guide_job'],
            reference_policy='frozen_guided_policy',proposal_policy='same_guided_full_response',
            gate='primary_task_complete_true',gate_uses_primary_response=True,
            neutral_invariance_claim=False,scoring_inputs_recorded=True)
        cells.append(cell)
    current=json.loads(MANIFEST.read_text())
    if alive(current.get('scheduler_pid'),MARKER):os.kill(current['scheduler_pid'],signal.SIGTERM)
    current=json.loads(MANIFEST.read_text());current['cells']=cells+current['cells']
    current['arms'].append('completion_guided_hard')
    current.update(total_trials=len(current['cells']),completion_gate_added_at=datetime.now(timezone.utc).isoformat())
    save(current)
    out=dict(created_at=datetime.now(timezone.utc).isoformat(),new_actor_trials=14,cells=cells,
        source_snapshot=str(SOURCE),selection='All fourteen original guided slots; no filtering by observed outcomes.',
        paired_factor='Same guided primary, independent full proposal, canonical judge and hard direction rule as v11. '
            'Only attempt candidate/judge after an eligible primary declares task_complete true. No extra gate scorer.',
        no_new_base_guide_or_neutral=True,primary_reply_cap=80000,returned_output_cap=131072,
        official_agent_timeouts=True,maximum_host_concurrency=8,
        hidden_reward_used_online=False,actor_parameters_fit=False,
        conditional_math='Oracle pointwise higher-Q selection has nonnegative same-resource advantage for any primary-dependent gate. '
            'This does not imply neutral invariance or finite-temperature MH/Gibbs preservation.',
        uncertainty='Misses opportunities before completion and cannot recover time already spent on a bad plan. '
            'Real completion scoring, total cost and success benefit remain unknown.',
        development_adaptation='Cost-focused developmental ablation, not held-out confirmation.')
    ADDITION.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(dict(queue=str(ADDITION),added_trials=14,design_slots=current['total_trials'])))


if __name__=='__main__':
    main()
