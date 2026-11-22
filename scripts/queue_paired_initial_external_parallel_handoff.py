"""Preserve live f8 runner; independently own c19, at most four actors per model.

The earlier loaded sequencer's manifest-exists guard prevents duplicate c19.
This owner records both group results and the explicit ownership handoff.
"""
import asyncio
import json
import os
from scripts import queue_paired_initial_external_pilot as queue
from scripts.queue_paired_initial_external_next_groups import GROUPS, group_commands

OUTPUT = queue.ROOT / 'artifacts/paired_initial_external_parallel_handoff_20261011.json'
F8 = queue.ROOT / 'artifacts/paired_initial_external_f8_pilot_queue_20261011.json'
SEQUENTIAL = queue.ROOT / 'artifacts/paired_initial_external_next_groups_queue_20261011.json'


async def main():
    if OUTPUT.exists(): raise RuntimeError('Parallel handoff owner already exists; no duplicate runner')
    old = json.loads(SEQUENTIAL.read_text())
    original_f8 = json.loads(F8.read_text())
    if original_f8['task'] != GROUPS[0]['task']: raise RuntimeError('Existing f8 owner task changed')
    group = GROUPS[1]
    queue.TASK = group['task']
    queue.CACHE = queue.ROOT / group['cache']
    queue.PREPARATION = queue.ROOT / group['preparation']
    queue.OUTPUT = queue.ROOT / 'artifacts/paired_initial_external_c19_pilot_queue_20261011.json'
    queue.CANARY_NAME = 'paired-external-native-initial-fork-c19-20261011'
    queue.CANARY_REPORT = queue.ROOT / 'artifacts' / queue.CANARY_NAME / 'report.json'
    queue.CANARY_LOG = queue.ROOT / 'artifacts/paired_initial_external_native_canary_c19_20261011.log'
    queue.commands = lambda: group_commands(group)
    canary, pilots = queue.commands()
    manifest = dict(pid=os.getpid(), started_at=queue.utc(), phase='parallel_existing_f8_and_independent_c19',
                    old_f8_controller_pid=old['pid'], f8_manifest=str(F8), c19_manifest=str(queue.OUTPUT),
                    protocol=str(queue.INITIAL_HEAD_PROTOCOL), groups=[g['task'] for g in GROUPS],
                    maximum_model_actor_continuations_per_endpoint=4, maximum_total_model_actor_continuations=8,
                    prepared_VM_count_is_not_model_actor_count=True, canaries_use_model_calls=0,
                    hosts=['109.22.128.148', '109.22.128.161'], research_capacity_145_152_used=0,
                    current_f8_restarted=False, current_f8_VM_changed=False,
                    automatic_actor_retries=0, actor_weights_changed=False, scorer_fitted=False,
                    ownership_handoff='Independent c19 creates the same owner manifest before the old sequencer reaches c19. The old native exists guard refuses a duplicate; no live f8 restart or process injection.',
                    c19_reviewable_commands=dict(canary=canary, pilots=pilots))
    def save(): OUTPUT.write_text(json.dumps(manifest, indent=2)+'\n')
    save(); print('PARALLEL_HANDOFF_START', os.getpid(), str(OUTPUT), flush=True)
    await queue.main()
    while True:
        f8 = json.loads(F8.read_text()); c19 = json.loads(queue.OUTPUT.read_text())
        manifest['group_readback'] = [dict(task=d['task'], phase=d['phase'],
                                         pilots=[dict(model=p['model'], phase=p['phase'], pid=p.get('pid'), result_readback=p.get('result_readback')) for p in d['pilots']])
                                       for d in (f8, c19)]
        manifest['last_readback_at'] = queue.utc(); save()
        terminal = all(d['phase'].startswith('terminal_') or d['phase'] == 'completed_bounded_pilots' for d in (f8, c19))
        old_live = (queue.ROOT / f'/proc/{old["pid"]}').exists()
        # A loaded earlier sequencer may naturally finish its f8 await before
        # the independent c19 owner; its same-path exists guard blocks reruns.
        if terminal and not old_live:
            old_report = json.loads(SEQUENTIAL.read_text())
            old_report.update(phase='ownership_handed_to_parallel_group_owner', parallel_handoff_manifest=str(OUTPUT),
                              finished_at=queue.utc(), no_duplicate_c19_started=True)
            SEQUENTIAL.write_text(json.dumps(old_report, indent=2)+'\n')
            manifest.update(phase='completed_parallel_group_handoff', finished_at=queue.utc()); save(); break
        await asyncio.sleep(180)
    print('PARALLEL_HANDOFF_END', str(OUTPUT), flush=True)


if __name__ == '__main__': asyncio.run(main())
