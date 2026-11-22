"""One bounded exact-ready original training-group owner, no automatic retry."""
import argparse
import asyncio
import os
from pathlib import Path
from scripts import queue_paired_initial_external_pilot as queue
from scripts.queue_paired_initial_external_next_groups import group_commands
from scripts.shared_endpoint_actor_reservations import acquire,adopt,release,snapshot,canonical_endpoint
from scripts.paired_external_collection_support import INITIAL_HEAD_PROTOCOL,LOW_RESOURCE_INITIAL_HEAD_PROTOCOL


async def main(args):
    group = dict(task=args.task, tag=args.tag)
    queue.TASK = args.task
    queue.CACHE = Path(args.cache)
    queue.PREPARATION = Path(args.preparation)
    queue.OUTPUT = queue.ROOT / f'artifacts/paired_initial_external_{args.tag}_pilot_queue_20261011.json'
    queue.CANARY_NAME = f'paired-external-native-initial-fork-{args.tag}-20261011'
    queue.CANARY_REPORT = queue.ROOT / 'artifacts' / queue.CANARY_NAME / 'report.json'
    queue.CANARY_LOG = queue.ROOT / f'artifacts/paired_initial_external_native_canary_{args.tag}_20261011.log'
    queue.MODELS = [dict(m, api_base=args.q36_api_base) if m['label'] == 'q36' else m for m in queue.MODELS]
    queue.commands = lambda: group_commands(group)
    if Path(args.protocol).resolve() not in (INITIAL_HEAD_PROTOCOL.resolve(),LOW_RESOURCE_INITIAL_HEAD_PROTOCOL.resolve()):raise RuntimeError('Group protocol is not a frozen approved initial stratum')
    queue.INITIAL_HEAD_PROTOCOL=Path(args.protocol).resolve()
    if queue.INITIAL_HEAD_PROTOCOL==LOW_RESOURCE_INITIAL_HEAD_PROTOCOL.resolve():
        queue.PAIR_TRIALS_DIR=queue.ROOT/'artifacts/paired_external_collection_L8192_20261012'
    if args.reuse_native_canary:
        if queue.INITIAL_HEAD_PROTOCOL!=LOW_RESOURCE_INITIAL_HEAD_PROTOCOL.resolve():raise RuntimeError('Physical canary reuse only for explicitly approved same-native-resource stratum')
        queue.REUSE_PASSED_CANARY_REPORT=Path(args.reuse_native_canary).resolve();queue.CANARY_REPORT=queue.REUSE_PASSED_CANARY_REPORT
    if args.resume_existing_pilots:
        for role in ['Q36','Q35']:os.environ.pop('PAIRED_'+role+'_RESERVATION_TOKEN',None)
        await queue.resume_existing_pilots()
        return
    if args.native_first_model_admission:
        # A zero-model native canary needs no model-server reservation. After
        # it passes/cleans up, each model driver independently acquires two slots.
        for role in ['Q36','Q35']:os.environ.pop('PAIRED_'+role+'_RESERVATION_TOKEN',None)
        await queue.main()
        return
    if args.independent_model_admission:
        if queue.INITIAL_HEAD_PROTOCOL!=LOW_RESOURCE_INITIAL_HEAD_PROTOCOL.resolve() or not args.reuse_native_canary:
            raise RuntimeError('Independent admission requires approved low stratum and an already passed same-native initial canary')
        # Both per-model drivers already acquire their own two-slot claim
        # before creating a Trial; one host waiting must not idle another.
        # Clear inherited future bundle tokens; no live claim is released here.
        for role in ['Q36','Q35']:os.environ.pop('PAIRED_'+role+'_RESERVATION_TOKEN',None)
        await queue.main()
        return
    _,pilots=queue.commands();claims=[]
    try:
        while len(claims)<2:
            for pilot in pilots:
                existing=next((r for r in snapshot()['reservations'] if r['job']==pilot['name'] and r['kind']=='paired-guide-collection'),None)
                if existing:
                    if existing['slots']!=2 or existing['endpoint']!=canonical_endpoint(pilot['api_base']):raise RuntimeError('Planned pair reservation resource mismatch')
                    claim=adopt(existing['token'])
                else:claim=acquire(pilot['api_base'],2,pilot['name'],'paired-guide-collection')
                if claim is None:break
                claims.append(claim)
                os.environ['PAIRED_'+pilot['label'].upper()+'_RESERVATION_TOKEN']=claim['token']
            if len(claims)<2:
                for claim in claims:release(claim['token'],reason='pair_bundle_not_started_capacity_wait')
                claims=[]
                await asyncio.sleep(180)
        await queue.main()
    finally:
        for claim in claims:release(claim['token'],reason='group_owner_finished_after_pair_children_and_cleanup')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('task', 'tag', 'cache', 'preparation', 'q36-api-base'):
        parser.add_argument('--'+name, required=True)
    parser.add_argument('--protocol',default=str(INITIAL_HEAD_PROTOCOL))
    parser.add_argument('--reuse-native-canary')
    parser.add_argument('--independent-model-admission',action='store_true')
    parser.add_argument('--resume-existing-pilots',action='store_true')
    parser.add_argument('--native-first-model-admission',action='store_true')
    asyncio.run(main(parser.parse_args()))
