"""Complete BN command readback with no fresh model request, including failures."""
import asyncio
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import sys

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path[:0]=[str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']


async def main():
    from dotenv import load_dotenv
    from loguru import logger
    from scripts import execute_historical_repair_rollouts_round111 as rollout
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for name in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY'):
        os.environ.pop(name,None)
    logger.remove();logger.disable('agentbay');logging.basicConfig(level=logging.ERROR)
    old=ROOT/'artifacts/historical_repair_rollouts_format_readback_round111_20261015/bn-fit-modify-g54'
    assert json.loads((old/'result.json').read_text())['cleanup_complete']
    assert not (old/'proposal_followup-generation.json').exists()
    source=ROOT/'artifacts/historical_repair_rollouts_round111_20261015'
    for name in ('new_repair','primary_followup','proposal_followup','reasoned_repair_followup'):
        assert (source/'bn-fit-modify-g54'/(name+'-generation.json')).exists()
    out=ROOT/'artifacts/bn_cached_replay_round121_20261015'
    out.mkdir(exist_ok=False)
    rollout.OUT=out;rollout.CACHED_GENERATIONS=source
    rollout.CACHE_ONLY=True;rollout.REPLAY_IDLE_PACING=True
    rollout.save(out/'protocol.json',dict(pid=os.getpid(),at=datetime.now(timezone.utc).isoformat(),
        source=str(source),model_requests_enabled=False,new_seed_runs=False,
        parse_failures_and_incomplete_responses='Retain without executing or resampling.',
        replay='Same past command strings; wait for real foreground completion instead of replaying empty timed waits.',
        fidelity='Require the recorded public error and an idle common parent before three filesystem branches.',
        resources='Original task image, CPU, memory and diagnostic time limit.',
        scope='Cached action effects; unavailable continuations are not a completed policy rollout or expected Q.'))
    protocol=json.loads((ROOT/'artifacts/qwen35_candidate_replay_round94_20261014/protocol.json').read_text())
    spec=next(row for row in protocol['cases'] if row['task']=='bn-fit-modify')
    await rollout.run_case(spec)


if __name__=='__main__':asyncio.run(main())
