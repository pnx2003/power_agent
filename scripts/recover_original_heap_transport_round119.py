"""Relay the unchanged published image after mirror-only preparation failed.

Uses the existing AgentBay file-transfer path, without a local Docker daemon.
Only the proved zero-generation, cleaned preparation attempt is retried.
"""
import asyncio
from datetime import datetime,timezone
import json
import logging
from pathlib import Path
import os
import re
import shlex
import sys

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path[:0]=[str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
SOURCE=ROOT/'artifacts/historical_repair_rollouts_round111_20261015'
DEST=ROOT/'artifacts/heap_original_transport_recovery_round119_20261015'
ARCHIVE=ROOT/'artifacts/terminal_bench_image_relay_round119_20261015/heap-original.tar.gz'


async def main(reuse_saved_commands=False):
    global DEST
    from dotenv import load_dotenv
    from loguru import logger
    from scripts import execute_historical_repair_rollouts_round111 as rollout
    from scripts import tb21_classic_store_recovery_round89 as environment_module
    from scripts import shared_endpoint_actor_reservations as reservations
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for k in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY'):os.environ.pop(k,None)
    logger.remove();logger.disable('agentbay');logging.basicConfig(level=logging.ERROR)
    failed=SOURCE/'custom-memory-heap-crash-g22'
    old=json.loads((failed/'result.json').read_text())
    assert old['cleanup_complete'] and old['phase']=='diagnostic_incomplete'
    assert not list(failed.glob('*generation.json'))
    assert ARCHIVE.is_file()
    previous=DEST
    if reuse_saved_commands:
        saved=json.loads((previous/'custom-memory-heap-crash-g22/result.json').read_text())
        assert saved['cleanup_complete'] and saved['phase']=='invalid_new_repair_action'
        generation=json.loads((previous/'custom-memory-heap-crash-g22/new_repair-generation.json').read_text())
        commands,_,mode=rollout.parsed_commands(generation['response'])
        assert commands and mode=='verbatim_tool_command_list_fragment'
        rollout.CACHED_GENERATIONS=previous
        DEST=ROOT/'artifacts/heap_original_format_readback_round119_20261015'
    DEST.mkdir(exist_ok=False)
    rollout.OUT=DEST
    original=environment_module.ClassicStoreEnvironment
    class OriginalArchiveEnvironment(original):
        async def _pull_image(self,image):
            if 'alexgshaw/custom-memory-heap-crash:20251031' not in image:
                return await super()._pull_image(image)
            remote='/tmp/heap-original-task-image.tar.gz'
            rollout.save(DEST/'transport.json',dict(phase='uploading_original_archive',archive_bytes=ARCHIVE.stat().st_size,
                source='registry-1.docker.io/alexgshaw/custom-memory-heap-crash:20251031',task_image=image,
                modified_or_rebuilt=False,started_at=datetime.now(timezone.utc).isoformat()))
            await self._upload_to_vm(str(ARCHIVE),remote)
            loaded=await self._vm_exec('sudo docker load --input '+shlex.quote(remote),timeout_sec=1800)
            if loaded.return_code:
                raise RuntimeError('Original image archive import failed: '+re.sub(r'[0-9a-fA-F]{16,}','[omitted]',loaded.stderr or '')[-500:])
            alias='registry-1.docker.io/alexgshaw/custom-memory-heap-crash:20251031'
            tagged=await self._vm_exec('sudo docker tag '+shlex.quote(alias)+' '+shlex.quote(image),timeout_sec=30)
            if tagged.return_code or not await self._image_is_ready(image):
                raise RuntimeError('Loaded original image alias was not ready')
            rollout.save(DEST/'transport.json',dict(phase='original_image_loaded',archive_bytes=ARCHIVE.stat().st_size,
                original_published_tag=image,modified_or_rebuilt=False,local_docker_daemon_used=False))
    environment_module.ClassicStoreEnvironment=OriginalArchiveEnvironment
    # Share the same one-extra-slot ceiling with the SQLite diagnostic. Old
    # comparator workers keep their existing, stricter limit of eight.
    reservations.CAP=9
    with reservations.locked_registry() as registry:registry['cap_per_endpoint']=9
    protocol=json.loads((ROOT/'artifacts/qwen35_candidate_replay_round94_20261014/protocol.json').read_text())
    spec=next(s for s in protocol['cases'] if s['task']=='custom-memory-heap-crash')
    rollout.save(DEST/'protocol.json',dict(pid=os.getpid(),created_at=datetime.now(timezone.utc).isoformat(),
        source_attempt=str(failed),source_attempt_model_calls=0,source_attempt_cleaned=True,
        change='Only original image transport: archive pulled from the original published Docker Hub tag.',
        same_candidate_protocol=True,native_reply_cap=96000,original_task_CPU_memory=True,
        new_seed_runs=False,extra_admission_ceiling=9,backend_ceiling=12,
        saved_command_replay=reuse_saved_commands,
        cached_initial_generation_source=str(previous) if reuse_saved_commands else None,
        format_change='Only read the exact command-list fragment; ignore model-written observations.' if reuse_saved_commands else None))
    try:
        await rollout.run_case(spec)
    finally:
        with reservations.locked_registry() as registry:registry['cap_per_endpoint']=8


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reuse-saved-commands',action='store_true')
    args=parser.parse_args()
    asyncio.run(main(args.reuse_saved_commands))
