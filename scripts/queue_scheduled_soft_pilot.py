"""Matched objective and pre-response scheduling ablations; reuse guide/base."""
import json
import os
from pathlib import Path
import shutil
import signal
from datetime import datetime, timezone

from harbor.models.job.config import JobConfig
from scripts.run_research_expanded_boundary import ROOT, MANIFEST, MARKER, save
from scripts.run_tb21_v79_sampling import alive

SOURCE = ROOT/'artifacts/research_scheduled_soft_v7_source_20261011'
ADDITION = ROOT/'artifacts/research_scheduled_soft_v7_queue_20261011.json'


def main():
    if ADDITION.exists():
        print(json.dumps(dict(queue=str(ADDITION), status='already_recorded')))
        return
    native = json.loads((ROOT/'artifacts/scheduled_soft_native_preflight_20261011.json').read_text())
    math = json.loads((ROOT/'artifacts/soft_policy_mh_improvement_math_20261011.json').read_text())
    schedule = json.loads((ROOT/'artifacts/critic_offset_schedule_math_20261011.json').read_text())
    assert native['passed'] and {row['host'] for row in native['probes']} == {153, 161}
    assert math['stochastic_mdps'] == 128 and schedule['distributions'] == 512
    assert '26 passed' in (ROOT/'logs/scheduled_soft_tests_20261011.log').read_text()
    for directory in ['power_agent', 'scripts']:
        shutil.copytree(ROOT/directory, SOURCE/directory,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copyfile(ROOT/'artifacts/research_context_delayed_v6_source_20261011/compiled_training_experience.json',
                    SOURCE/'compiled_training_experience.json')
    m = json.loads(MANIFEST.read_text())
    cells = []
    for host in [148, 157]:
        for task in ['query-optimize', 'financial-document-processor', 'nginx-request-logging']:
            template = next(c for c in m['cells'] if c['host'] == host and c['task'] == task and c['arm'] == 'guide')
            for arm in ['context_value', 'soft_value', 'late_soft_value']:
                cfg = json.loads(Path(template['config']).read_text())
                name = f'research-v7-{arm}-{task}-seed{template["seed"]}-remote{host}-20261011'
                cfg['job_name'] = name
                actor = cfg['agents'][0]
                actor.update(name=arm, concurrency_group=name,
                    import_path='power_agent.scheduled_soft_action_mh:ScheduledSoftActionMH')
                actor['kwargs'].update(experience_use_guide=False, experience_proposal_weight=.5,
                    reference_anchor_reasoning=True,
                    reference_value_tilt='binary_success_mgf' if arm == 'context_value' else 'exponential_mean',
                    mh_min_observed_turns=3 if arm == 'late_soft_value' else 0,
                    public_value_lambda=4., action_score_timeout_sec=30.,
                    experience_index_path=str(SOURCE/'compiled_training_experience.json'))
                JobConfig.model_validate(cfg)
                path = ROOT/'artifacts'/f'{name}.json'
                path.write_text(json.dumps(cfg, indent=2)+'\n')
                cells.append(dict(host=host, task=task, arm=arm, seed=template['seed'],
                    agent_timeout_sec=template['agent_timeout_sec'], model_name=template['model_name'],
                    config=str(path), job=str(ROOT/'jobs'/name), log=str(ROOT/'logs'/f'{name}.log'),
                    source_snapshot=str(SOURCE), status='prepared', pid=None,
                    transport_revision='input-logprob1', delayed_acceptance=True,
                    value_objective_revision='scheduled-soft1',
                    matched_guide_job=template['job']))
    current = json.loads(MANIFEST.read_text())
    if alive(current.get('scheduler_pid'), MARKER):
        os.kill(current['scheduler_pid'], signal.SIGTERM)
    current = json.loads(MANIFEST.read_text())
    current['cells'] = cells + current['cells']
    current['arms'] += ['soft_value', 'late_soft_value']
    current.update(total_trials=len(current['cells']),
                   scheduled_soft_added_at=datetime.now(timezone.utc).isoformat())
    save(current)
    out = dict(created_at=datetime.now(timezone.utc).isoformat(), total_trials=18,
        cells=cells, source_snapshot=str(SOURCE), parent_manifest=str(MANIFEST),
        no_new_base_trials=True, max_host_concurrency=8,
        hidden_reward_used_online=False, official_agent_timeouts=True,
        primary_reply_cap=80000, returned_output_cap=131072,
        objective_comparison='soft_value versus context_value changes only the exp(lambda*Qhat) versus binary-MGF potential.',
        schedule_comparison='late_soft_value versus soft_value changes only the fixed incoming-history gate: begin after three observed turns.',
        hypothesis='The exponential proxy target cancels state-only Q offsets; delaying early search may reduce cost when the early critic is weak.',
        limits='Uncalibrated A/B values remain proxies, not oracle Q. Three development tasks on two Qwen3.6 hosts; not held-out improvement evidence. '
               'Same-host/task/seed guide reused; host load and generation randomness may differ. No actor RL or label fitting.')
    ADDITION.write_text(json.dumps(out, indent=2)+'\n')
    print(json.dumps(dict(queue=str(ADDITION), added_trials=18, design_slots=current['total_trials'])))


if __name__ == '__main__':
    main()
