"""Corrected feedback adapter; separate gateway, never alters the running round307.

Main sampling, worker sampling, response cap and per-arm cap are inherited.
Starting this file requires a separate experiment destination and launcher.
"""
import os
import sys
import json
from pathlib import Path
import uvicorn
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import clawarena_paired_proxy_round307 as gateway
from power_agent.clawarena_feedback_signal_round309 import tool_error

gateway.tool_error = tool_error
if __name__ == '__main__':
    gateway.DEST = Path(os.environ['CLAW_PAIRED_DEST'])
    gateway.DEST.mkdir(parents=True, exist_ok=True)
    gateway.SCENARIOS = [row['scenario_id'] for row in json.loads((gateway.DEST/'inventory.json').read_text()) if row['status']=='queued']
    uvicorn.run(gateway.app, host='127.0.0.1', port=18723, log_level='warning')
