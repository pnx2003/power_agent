"""Freeze the ordinal-flow development comparison; preserve other queues."""
import json
import os
from pathlib import Path
import shutil
import signal
from datetime import datetime, timezone

from harbor.models.job.config import JobConfig
from scripts.run_research_expanded_boundary import ROOT, MANIFEST, MARKER, save
from scripts.run_tb21_v79_sampling import alive

SOURCE = ROOT/'artifacts/research_pairwise_transport_v8_source_20261011'
ADDITION = ROOT/'artifacts/research_pairwise_transport_v8_queue_20261011.json'


def main():
    if ADDITION.exists():
        print(json.dumps(dict(queue=str(ADDITION), status='already_recorded')))
        return
    native = json.loads((ROOT/'artifacts/pairwise_transport_native_preflight_20261011.json').read_text())
    math = json.loads((ROOT/'artifacts/pairwise_policy_transport_math_20261011.json').read_text())
    assert native['passed'] and {row['host'] for row in native['probes']} == {153, 161}
    for row in native['probes']:
        ledger = row['generation_ledger']
        assert row['returned_tokens']-ledger['incumbent_generated_tokens']-ledger['proposal_generated_tokens'] == 2
    assert math['distributions'] == 1024 and math['stochastic_mdps'] == 128
    assert '29 passed' in (ROOT/'logs/pairwise_transport_tests_20261011.log').read_text()
    for directory in ['power_agent', 'scripts']:
        shutil.copytree(ROOT/directory, SOURCE/directory,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copyfile(ROOT/'artifacts/research_context_delayed_v6_source_20261011/compiled_training_experience.json',
                    SOURCE/'compiled_training_experience.json')
    m = json.loads(MANIFEST.read_text())
    cells = []
    for host in [153, 161]:
        for task in ['query-optimize', 'financial-document-processor', 'nginx-request-logging']:
            template = next(c for c in m['cells'] if c['host'] == host and c['task'] == task and c['arm'] == 'guide')
            for arm in ['pair_value', 'pair_neutral']:
                cfg = json.loads(Path(template['config']).read_text())
                name = f'research-v8-{arm}-{task}-seed{template["seed"]}-remote{host}-20261011'
                cfg['job_name'] = name
                actor = cfg['agents'][0]
                actor.update(name=arm, concurrency_group=name,
                    import_path='power_agent.pairwise_action_transport:PairwiseActionTransport')
                actor['kwargs'].update(experience_use_guide=False, experience_proposal_weight=.5,
                    reference_anchor_reasoning=True, reference_value_tilt='exponential_mean',
                    public_value_lambda=1. if arm == 'pair_value' else 0.,
                    pair_preference_scale=1. if arm == 'pair_value' else 0.,
                    action_score_timeout_sec=30.,
                    experience_index_path=str(SOURCE/'compiled_training_experience.json'))
                JobConfig.model_validate(cfg)
                path = ROOT/'artifacts'/f'{name}.json'
                path.write_text(json.dumps(cfg, indent=2)+'\n')
                cells.append(dict(host=host, task=task, arm=arm, seed=template['seed'],
                    agent_timeout_sec=template['agent_timeout_sec'], model_name=template['model_name'],
                    config=str(path), job=str(ROOT/'jobs'/name), log=str(ROOT/'logs'/f'{name}.log'),
                    source_snapshot=str(SOURCE), status='prepared', pid=None,
                    transport_revision='input-logprob1', delayed_acceptance=True,
                    critic_semantics='canonical_pair_preference',
                    matched_guide_job=template['job']))
    current = json.loads(MANIFEST.read_text())
    if alive(current.get('scheduler_pid'), MARKER):
        os.kill(current['scheduler_pid'], signal.SIGTERM)
    current = json.loads(MANIFEST.read_text())
    current['cells'] = cells + current['cells']
    current['arms'] += ['pair_value', 'pair_neutral']
    current.update(total_trials=len(current['cells']),
                   pairwise_transport_added_at=datetime.now(timezone.utc).isoformat())
    save(current)
    out = dict(created_at=datetime.now(timezone.utc).isoformat(), total_trials=12,
        cells=cells, source_snapshot=str(SOURCE), parent_manifest=str(MANIFEST),
        no_new_base_trials=True, max_host_concurrency=8,
        hidden_reward_used_online=False, official_agent_timeouts=True,
        primary_reply_cap=80000, returned_output_cap=131072,
        paired_factor='pair_value versus pair_neutral changes only the preference exponent from 1 to 0; both request the same pair judge.',
        mathematical_scope='One transition per decision from original policy; correct ordinal preference implies nonnegative oracle-Q advantage. '
                           'Arbitrary nontransitive preferences do not imply an exact scalar-potential MH target.',
        scoring_protocol='One canonical pair prompt, two A/B input-logprob rows, no requested-token logprobs.',
        limits='Two models, three development tasks each. Correct LLM ordinal ranking and cost-normalized benchmark gain remain unproven. '
               'Reference density factors, all returned outputs and previous attempts remain charged. No actor training or label fitting.')
    ADDITION.write_text(json.dumps(out, indent=2)+'\n')
    print(json.dumps(dict(queue=str(ADDITION), added_trials=12, design_slots=current['total_trials'])))


if __name__ == '__main__':
    main()
