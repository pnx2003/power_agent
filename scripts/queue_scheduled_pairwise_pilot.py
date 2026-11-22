"""One-variable schedule ablation on the already registered pair tasks."""
import json
import os
from pathlib import Path
import shutil
import signal
from datetime import datetime, timezone

from harbor.models.job.config import JobConfig
from scripts.run_research_expanded_boundary import ROOT, MANIFEST, MARKER, save
from scripts.run_tb21_v79_sampling import alive

SOURCE = ROOT/'artifacts/research_scheduled_pairwise_v9_source_20261011'
ADDITION = ROOT/'artifacts/research_scheduled_pairwise_v9_queue_20261011.json'


def main():
    if ADDITION.exists():
        print(json.dumps(dict(queue=str(ADDITION), status='already_recorded')))
        return
    native = json.loads((ROOT/'artifacts/scheduled_pairwise_native_preflight_20261011.json').read_text())
    assert native['passed'] and {row['host'] for row in native['probes']} == {153,161}
    assert '32 passed' in (ROOT/'logs/scheduled_pairwise_tests_20261011.log').read_text()
    for directory in ['power_agent','scripts']:
        shutil.copytree(ROOT/directory, SOURCE/directory,
            ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copyfile(ROOT/'artifacts/research_pairwise_transport_v8_source_20261011/compiled_training_experience.json',
        SOURCE/'compiled_training_experience.json')
    m = json.loads(MANIFEST.read_text())
    templates = [c for c in m['cells'] if c['arm']=='pair_value']
    assert len(templates) == 14
    cells = []
    for template in templates:
        cfg = json.loads(Path(template['config']).read_text())
        name = cfg['job_name'].replace('research-v8b-', 'research-v9b-').replace('research-v8-', 'research-v9-')
        name = name.replace('-pair_value-', '-late_pair_value-')
        cfg['job_name'] = name
        actor = cfg['agents'][0]
        actor.update(name='late_pair_value', concurrency_group=name,
            import_path='power_agent.scheduled_pairwise_action_transport:ScheduledPairwiseActionTransport')
        actor['kwargs'].update(mh_min_observed_turns=3,
            experience_index_path=str(SOURCE/'compiled_training_experience.json'))
        assert actor['override_timeout_sec'] is None and cfg['timeout_multiplier']==1.
        assert actor['kwargs']['llm_kwargs']['max_tokens']==80000
        assert actor['kwargs']['total_token_limit']==131072
        JobConfig.model_validate(cfg)
        path = ROOT/'artifacts'/f'{name}.json'
        path.write_text(json.dumps(cfg,indent=2)+'\n')
        cell = {k:template[k] for k in ['host','task','seed','agent_timeout_sec','model_name','transport_revision']}
        cell.update(arm='late_pair_value',config=str(path),job=str(ROOT/'jobs'/name),
            log=str(ROOT/'logs'/f'{name}.log'),source_snapshot=str(SOURCE),status='prepared',pid=None,
            matched_full_pair_job=template['job'],critic_semantics='canonical_pair_preference',
            schedule_frozen_before_response=True,minimum_observed_turns=3,
            evaluation_cohort=template.get('evaluation_cohort','three_task_dual_model_pilot'))
        cells.append(cell)
    current = json.loads(MANIFEST.read_text())
    if alive(current.get('scheduler_pid'),MARKER):
        os.kill(current['scheduler_pid'],signal.SIGTERM)
    current = json.loads(MANIFEST.read_text())
    current['cells'] = cells+current['cells']
    current['arms'].append('late_pair_value')
    current.update(total_trials=len(current['cells']),scheduled_pairwise_added_at=datetime.now(timezone.utc).isoformat())
    save(current)
    report = dict(created_at=datetime.now(timezone.utc).isoformat(),new_actor_trials=14,
        cells=cells,source_snapshot=str(SOURCE),no_new_base_or_guide_rollouts=True,
        official_agent_timeouts=True,primary_reply_cap=80000,returned_output_cap=131072,
        maximum_concurrency_per_host=8,selection_uses_reward=False,
        task_selection='All fourteen previously registered full-pair method slots, without selecting their outcomes.',
        development_adaptation='The schedule hypothesis was previously proposed and tested in soft-value variants. '
            'This combination is exploratory and follows interim full-pair/soft results; it is not independently held-out confirmation.',
        paired_factor='Changes only a pre-response gate: zero proposals before three observed turns. '
            'After opening, canonical pair prompt, proposal mixture, preference exponent, density correction and caps match the full pair method.',
        mathematical_scope='History-dependent identity/ordinal-kernel choice retains the conditional one-update oracle-Q improvement condition. '
            'No proof of actual judge accuracy or resource-adjusted advantage.',
        scoring_transport='Original compatible batched two-row input echoes. Sequential-echo cost profile showed no input saving and is not deployed.',
        hidden_reward_used_online=False,actor_parameters_fit=False)
    ADDITION.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(queue=str(ADDITION),added_trials=14,design_slots=current['total_trials'])))


if __name__ == '__main__':
    main()
