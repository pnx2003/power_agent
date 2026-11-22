"""Pre-register eight new live-evaluation tasks; reuse historical bases."""
import json
import os
from pathlib import Path
import random
import signal
import tomllib
from datetime import datetime, timezone

from harbor.models.job.config import JobConfig
from scripts.queue_pairwise_transport_pilot import SOURCE
from scripts.run_research_expanded_boundary import ROOT, MANIFEST, MARKER, save
from scripts.run_tb21_v79_sampling import alive

ADDITION = ROOT/'artifacts/research_pairwise_broader_queue_20261011.json'


def main():
    if ADDITION.exists():
        print(json.dumps(dict(queue=str(ADDITION), status='already_recorded')))
        return
    requests = json.loads((ROOT/'artifacts/base_critic_context_diagnostic_20261011/requests.json').read_text())
    assert requests['selected_without_reward'] and not requests['labels_in_prompts']
    eligible = []
    for row in requests['records']:
        if row['task'] in ['query-optimize', 'financial-document-processor', 'nginx-request-logging', 'filter-js-from-html']:
            continue
        official = tomllib.loads((Path('/cpfs01/pnx/terminal-bench-2-1/tasks')/row['task']/'task.toml').read_text())['agent']['timeout_sec']
        if official <= 900:
            eligible.append(dict(row, official_agent_seconds=official))
    selected = random.Random(2026101113).sample(sorted(eligible, key=lambda row:row['task']), 8)
    native = json.loads((ROOT/'artifacts/pairwise_transport_native_preflight_20261011.json').read_text())
    assert native['passed'] and SOURCE.exists()
    m = json.loads(MANIFEST.read_text())
    cells = [];references = []
    for index, row in enumerate(selected):
        host = [148, 157][index % 2]
        task = row['task']; seed = 2026108800+index
        guide = next(c for c in m['cells'] if c['host'] == host and c['arm'] == 'guide')
        pair = next(c for c in m['cells'] if c['arm'] == 'pair_value')
        assert guide['model_name'] == row['model'] == 'openai/Qwen/Qwen3.6-35B-A3B'
        for arm, template in [('pair_value', pair), ('guide', guide), ('base', guide)]:
            cfg = json.loads(Path(template['config']).read_text())
            name = f'research-v8b-{arm}-{task}-seed{seed}-remote{host}-20261011'
            cfg['job_name'] = name
            cfg['datasets'][0]['task_names'] = [task]
            actor = cfg['agents'][0]
            actor.update(name=arm, concurrency_group=name, model_name=row['model'])
            actor['kwargs'].update(api_base=f'http://109.22.128.{host}:18600/v1', sampling_seed=seed,
                experience_index_path=str(SOURCE/'compiled_training_experience.json'))
            actor['kwargs']['llm_kwargs']['tokenizer_path'] = '/cpfs01/pnx/models/Qwen/Qwen3.6-35B-A3B'
            assert actor['override_timeout_sec'] is None and cfg['timeout_multiplier'] == 1.
            JobConfig.model_validate(cfg)
            path = ROOT/'artifacts'/f'{name}.json'
            path.write_text(json.dumps(cfg, indent=2)+'\n')
            cell = dict(host=host, task=task, arm=arm, seed=seed,
                agent_timeout_sec=row['official_agent_seconds'], model_name=row['model'],
                config=str(path), job=str(ROOT/'jobs'/name), log=str(ROOT/'logs'/f'{name}.log'),
                source_snapshot=str(SOURCE), status='prepared', pid=None,
                evaluation_cohort='broader_eight_task_comparison', transport_revision='input-logprob1')
            if arm == 'base':
                cell.update(status='reused_existing_base', reuse_selection_pending=False,
                    reused_baseline_result=row['source_result'], reused_baseline_config=row['source_config'],
                    reuse_is_strict_model_host_seed_budget_match=False,
                    reuse_policy='Descriptive historical reference; no new base rollout.')
            cells.append(cell)
        references.append(dict(model=row['model'], task=task, config=row['source_config'],
            result=dict(result=row['source_result']), selection='Previously frozen configuration/path rule; labels not inspected for task selection.'))
    current = json.loads(MANIFEST.read_text())
    if alive(current.get('scheduler_pid'), MARKER):
        os.kill(current['scheduler_pid'], signal.SIGTERM)
    current = json.loads(MANIFEST.read_text())
    current['cells'] = cells+current['cells']
    current['tasks'] = sorted(set(current['tasks'])|{row['task'] for row in selected})
    current.setdefault('registered_historical_base_references', []).extend(references)
    current.update(total_trials=len(current['cells']), broader_pairwise_added_at=datetime.now(timezone.utc).isoformat())
    save(current)
    report = dict(created_at=datetime.now(timezone.utc).isoformat(), cells=cells,
        new_actor_trials=16, reused_historical_reference_slots=8,
        selected_tasks=[row['task'] for row in selected], selection_seed=2026101113,
        eligible_tasks=len(eligible), selection_uses_reward=False,
        selection_rule='Uniform random sample from the fixed native historical-base inventory, excluding four online pilot tasks, official actor timeout <=900 seconds for timely evaluation.',
        method_frozen_before_new_live_outcomes=True,
        method_source_snapshot=str(SOURCE), no_new_base_rollouts=True,
        strict_control='Fresh guide on same host/task/seed with same primary reply, total output and official deadline.',
        historical_control='Existing base is descriptive, with explicit source/budget differences and retrospective cutoff rule.',
        heldout_scope='New online evaluation tasks, not globally unseen tasks: included in aggregate offline critic diagnostics without actor fitting. '
                      'This is broader development evidence, not a final independent confirmatory test.',
        hidden_reward_used_online=False, actor_rl=False)
    ADDITION.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(dict(queue=str(ADDITION), new_actor_trials=16, reused_base_slots=8,
        selected_tasks=report['selected_tasks'], design_slots=current['total_trials'])))


if __name__ == '__main__':
    main()
