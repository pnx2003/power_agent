"""After the original diagnostic ends, execute parseable saved tool envelopes.

Do not resample a failed candidate. Reuse the exact returned command strings;
retain the original attempt, costs and protocol error separately.
"""
import asyncio
from datetime import datetime,timezone
import json
import logging
import os
from pathlib import Path
import sys

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path[:0]=[str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
from scripts import execute_historical_repair_rollouts_round111 as rollout
SOURCE=ROOT/'artifacts/historical_repair_rollouts_round111_20261015'
DEST=ROOT/'artifacts/historical_repair_rollouts_format_readback_round111_20261015'


def live(pid):
    try:return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[0]!='Z'
    except FileNotFoundError:return False


async def main():
    from dotenv import load_dotenv
    from loguru import logger
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for k in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY'):os.environ.pop(k,None)
    logger.remove();logger.disable('agentbay');logging.basicConfig(level=logging.ERROR)
    DEST.mkdir(exist_ok=False)
    source=json.loads((SOURCE/'protocol.json').read_text())
    state=dict(pid=os.getpid(),source_pid=source['pid'],phase='waiting_for_original_diagnostic',
               started_at=datetime.now(timezone.utc).isoformat(),new_seed_runs=False,
               adaptation='Extract command-array tool envelope verbatim; reuse previously returned generations and preserve original costs.')
    rollout.save(DEST/'controller.json',state)
    while live(source['pid']):await asyncio.sleep(15)
    invalid=[]
    for f in SOURCE.glob('*/result.json'):
        r=json.loads(f.read_text())
        if not r.get('cleanup_complete'):continue
        files=[]
        if r.get('phase')=='invalid_new_repair_action':files.append(f.parent/'new_repair-generation.json')
        files.extend(f.parent/(b['role']+'_followup-generation.json')
                     for b in r.get('branches',[]) if b.get('followup_invalid'))
        for file in files:
            generation=json.loads(file.read_text())
            commands,error,mode=rollout.parsed_commands(generation.get('response',''))
            if commands and mode in ('verbatim_command_tool_array','single_fenced_shell_heredoc'):
                invalid.append(r['task']);break
    protocol=json.loads((ROOT/'artifacts/qwen35_candidate_replay_round94_20261014/protocol.json').read_text())
    selected=[s for s in protocol['cases'] if s['task'] in invalid]
    state.update(phase='replaying_saved_commands',tasks=invalid,only_protocol_invalid_retried=True)
    rollout.save(DEST/'controller.json',state)
    rollout.OUT=DEST;rollout.CACHED_GENERATIONS=SOURCE
    semaphore=asyncio.Semaphore(2)
    async def admitted(spec):
        async with semaphore:await rollout.run_case(spec)
    await asyncio.gather(*(admitted(s) for s in selected))
    state.update(phase='terminal',finished_at=datetime.now(timezone.utc).isoformat())
    rollout.save(DEST/'controller.json',state)


if __name__=='__main__':asyncio.run(main())
