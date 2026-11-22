"""Owned bounded f8 -> c19 group queue, fixed source/protocol; four actors per group.

Every group gets a fresh zero-model exact-image import/fork/resource canary,
then separate Q36/Q35 pairs. No task/reward selection, automatic retry or fitting.
"""
import asyncio
import json
import os
from pathlib import Path
from scripts import queue_paired_initial_external_pilot as queue

GROUPS = [
    dict(task='task_000000_f8baca82', tag='f8',
         cache='artifacts/tmax_native_training_image_cache_prepared_warm_20261011',
         preparation='artifacts/tmax_training_environment_probe_f8_exact_image_warm_canary_20261011.json'),
    dict(task='task_000000_c19dda5b', tag='c19',
         cache='artifacts/tmax_native_training_image_cache_public_base_retry_20261011',
         preparation='artifacts/tmax_training_environment_probe_c19_original_base_retry_20261011.json'),
]
OUTPUT = queue.ROOT / 'artifacts/paired_initial_external_next_groups_queue_20261011.json'


def group_commands(group):
    task, tag = group['task'], group['tag']
    canary = [queue.PYTHON, '-m', 'scripts.probe_paired_external_native_fork',
              '--task-root', str(queue.TASK_ROOT), '--task', task,
              '--native-image-cache', str(queue.CACHE), '--name', queue.CANARY_NAME,
              '--capture-batches', '0']
    pilots = []
    for model in queue.MODELS:
        name = f'tmax-{tag}-initial-head-{model["label"]}-training-pilot-20261011'
        args = [queue.PYTHON, '-m', 'scripts.run_paired_external_guide_collection',
                '--task-root', str(queue.TASK_ROOT), '--task', task,
                '--native-image-cache', str(queue.CACHE), '--compiled-guide', str(queue.GUIDE),
                '--resource-canary', str(queue.CANARY_REPORT), '--protocol', str(queue.INITIAL_HEAD_PROTOCOL),
                '--split', 'training', '--fit-allowed', '--head-barrier', '--capture-batches', '0',
                '--name', name, '--model', model['model'], '--api-base', model['api_base'],
                '--tokenizer', model['tokenizer'], '--seed', '2026101991']
        pilots.append(dict(**model, name=name, argv=args, phase='not_started',
                           log=str(queue.ROOT / 'artifacts' / f'paired_initial_external_{tag}_{model["label"]}_pilot_20261011.log'),
                           trial_dir=str(queue.PAIR_TRIALS_DIR / name)))
    return canary, pilots


async def main():
    if OUTPUT.exists():
        raise RuntimeError('Owner manifest exists: do not duplicate group canaries/pairs')
    manifest = dict(pid=os.getpid(), started_at=queue.utc(), phase='running_predeclared_group_sequence',
                    protocol=str(queue.INITIAL_HEAD_PROTOCOL), capture_batches=0,
                    source_selection='Root predeclared cohort16 training groups; f8 then c19 strict ready environments. No new task selected using actor outcomes.',
                    model_priors_separate=True, maximum_active_actors_per_model=2, maximum_total_active_actors=4,
                    automatic_retries=0, scorer_fitted=False, original_queues_modified=False,
                    planned_groups=GROUPS, group_results=[])
    def save():
        OUTPUT.write_text(json.dumps(manifest, indent=2)+'\n')
    save()
    print('NEXT_GROUPS_QUEUE_START', os.getpid(), str(OUTPUT), flush=True)
    protocol = json.loads(queue.INITIAL_HEAD_PROTOCOL.read_text())
    for group in GROUPS:
        row = next(r for r in protocol['rows'] if r['task'] == group['task'])
        if row['split'] != 'training' or row['fit_allowed'] is not True:
            raise RuntimeError('Only predeclared training group is permitted in this queue')
        queue.TASK = group['task']
        queue.CACHE = queue.ROOT / group['cache']
        queue.PREPARATION = queue.ROOT / group['preparation']
        queue.OUTPUT = queue.ROOT / f'artifacts/paired_initial_external_{group["tag"]}_pilot_queue_20261011.json'
        queue.CANARY_NAME = f'paired-external-native-initial-fork-{group["tag"]}-20261011'
        queue.CANARY_REPORT = queue.ROOT / 'artifacts' / queue.CANARY_NAME / 'report.json'
        queue.CANARY_LOG = queue.ROOT / f'artifacts/paired_initial_external_native_canary_{group["tag"]}_20261011.log'
        queue.commands = lambda g=group: group_commands(g)
        manifest.update(active_task=group['task'], active_group_manifest=str(queue.OUTPUT)); save()
        await queue.main()
        result = json.loads(queue.OUTPUT.read_text())
        manifest['group_results'].append(dict(task=group['task'], public_instruction_group=row['public_instruction_group'],
                                              manifest=str(queue.OUTPUT), phase=result['phase'],
                                              pilots=[dict(model=p['model'], phase=p['phase'], result_readback=p.get('result_readback')) for p in result['pilots']]))
        save()
        if result['phase'] != 'completed_bounded_pilots':
            manifest.update(phase='terminal_group_condition_or_canary_failure', finished_at=queue.utc()); save(); return
    manifest.update(phase='completed_predeclared_group_sequence', finished_at=queue.utc()); save()
    print('NEXT_GROUPS_QUEUE_END', str(OUTPUT), flush=True)


if __name__ == '__main__':
    asyncio.run(main())
