"""One controlled reasoning-prefix ablation on all fourteen original guided slots."""
import json
import os
from pathlib import Path
import shutil
import signal
from datetime import datetime, timezone

from harbor.models.job.config import JobConfig
from scripts.run_research_expanded_boundary import ROOT, MANIFEST, MARKER, save
from scripts.run_tb21_v79_sampling import alive

SOURCE = ROOT/'artifacts/research_anchored_hard_v12_source_20261011'
ADDITION = ROOT/'artifacts/research_anchored_hard_v12_queue_20261011.json'


def main():
    if ADDITION.exists():
        print(json.dumps(dict(queue=str(ADDITION),status='already_recorded')))
        return
    native = json.loads((ROOT/'artifacts/anchored_hard_guided_native_preflight_20261011.json').read_text())
    math = json.loads((ROOT/'artifacts/anchored_guided_ordinal_math_20261011.json').read_text())
    assert native['passed'] and math['passed']
    assert {r['host'] for r in native['probes']} == {153,161}
    assert '24 passed' in (ROOT/'logs/anchored_hard_guided_tests_20261011.log').read_text()
    for directory in ['power_agent','scripts']:
        shutil.copytree(ROOT/directory,SOURCE/directory,
            ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copyfile(ROOT/'artifacts/research_hard_guided_v11_source_20261011/compiled_training_experience.json',
        SOURCE/'compiled_training_experience.json')
    m = json.loads(MANIFEST.read_text())
    templates = [c for c in m['cells'] if c['arm']=='guided_pair_hard'
        and c.get('evaluation_cohort')!='qwen35_second_seed_replication']
    assert len(templates)==14
    cells=[]
    for template in templates:
        cfg = json.loads(Path(template['config']).read_text())
        name = cfg['job_name'].replace('research-v11-guided_pair_hard-','research-v12-anchored_guided_hard-')
        cfg['job_name']=name
        actor=cfg['agents'][0]
        actor.update(name='anchored_guided_hard',concurrency_group=name,
            import_path='power_agent.anchored_hard_guided_transport:AnchoredHardGuidedTransport')
        actor['kwargs']['experience_index_path']=str(SOURCE/'compiled_training_experience.json')
        assert actor['override_timeout_sec'] is None and cfg['timeout_multiplier']==1.
        assert actor['kwargs']['total_token_limit']==131072 and actor['kwargs']['llm_kwargs']['max_tokens']==80000
        assert actor['kwargs']['pair_preference_scale']==1.
        JobConfig.model_validate(cfg)
        path=ROOT/'artifacts'/f'{name}.json';path.write_text(json.dumps(cfg,indent=2)+'\n')
        cell={k:template[k] for k in ['host','task','seed','agent_timeout_sec','model_name','transport_revision','evaluation_cohort']}
        cell.update(arm='anchored_guided_hard',config=str(path),job=str(ROOT/'jobs'/name),
            log=str(ROOT/'logs'/f'{name}.log'),source_snapshot=str(SOURCE),status='prepared',pid=None,
            matched_full_hard_job=template['job'],matched_guide_job=template['matched_guide_job'],
            reference_policy='frozen_guided_policy',proposal_policy='same_guided_suffix_given_retained_reasoning',
            density_correction_cancelled=True,scoring_inputs_recorded=True,
            decision_rule='higher_pair_preference_wins_ties_propose')
        cells.append(cell)
    current=json.loads(MANIFEST.read_text())
    if alive(current.get('scheduler_pid'),MARKER):
        os.kill(current['scheduler_pid'],signal.SIGTERM)
    current=json.loads(MANIFEST.read_text())
    current['cells']=cells+current['cells'];current['arms'].append('anchored_guided_hard')
    current.update(total_trials=len(current['cells']),anchored_hard_guided_added_at=datetime.now(timezone.utc).isoformat())
    save(current)
    out=dict(created_at=datetime.now(timezone.utc).isoformat(),new_actor_trials=14,cells=cells,
        source_snapshot=str(SOURCE),no_new_base_guide_or_neutral=True,official_agent_timeouts=True,
        primary_reply_cap=80000,returned_output_cap=131072,maximum_host_concurrency=8,
        selection='All fourteen original guided host/task/seed slots; no task selection by outcomes.',
        paired_factor='Same guided primary policy, deterministic preference rule, critic prompt and budgets as v11. '
            'Only candidate proposal changes from independent full reasoning to conditional resampling after '
            'the incumbent guided </think> prefix. Newly generated suffix output is charged; retained prefix incurs input cost.',
        hidden_reward_used_online=False,actor_parameters_fit=False,
        conditional_math='At fixed retained reasoning, equal guided suffix densities cancel. Oracle direction improves '
            'guide continuation Q; marginal reasoning probabilities remain unchanged. Exact weighted-error identity audited.',
        uncertainty='Anchoring cannot repair a bad reasoning mode, and does not dominate full-response oracle selection. '
            'Real critic direction, total-cost benefit and benchmark improvement are unknown.',
        development_adaptation='Exploratory cost ablation motivated by completed 28 guided trials; not held-out confirmation.')
    ADDITION.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(dict(queue=str(ADDITION),added_trials=14,design_slots=current['total_trials'])))


if __name__=='__main__':
    main()
