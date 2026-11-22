"""Replacement gateway retaining its official history and frozen policy."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ['ROUND440_GATEWAY_SOURCE'])
sys.path[:0] = [str(SOURCE), str(ROOT)]
import scripts, power_agent
scripts.__path__ = [str(SOURCE / 'scripts'), *scripts.__path__]
power_agent.__path__ = [str(SOURCE / 'power_agent'), str(ROOT / 'power_agent'), *power_agent.__path__]
from scripts import research_sampling_gateway_round326 as gateway
from power_agent.claw_rehydrate_round440 import install

if gateway.progress_adapter is not None:
    install(gateway.progress_adapter)

if __name__ == '__main__':
    import uvicorn
    uvicorn.run(gateway.gateway.app, host='127.0.0.1',
                port=int(os.environ['RESEARCH_GATEWAY_PORT']), log_level='warning')
