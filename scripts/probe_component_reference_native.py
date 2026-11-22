"""Native component-kernel protocol and returned-output ledger preflight."""
import asyncio
import json
from pathlib import Path

from power_agent.component_reference_action_mh import ComponentReferenceActionMH
from scripts.probe_base_reference_action_mh import probe


async def main():
    rows=await asyncio.gather(*(probe(host,'openai/Qwen/Qwen3.6-35B-A3B',
        '/cpfs01/pnx/models/Qwen/Qwen3.6-35B-A3B',
        actor_class=ComponentReferenceActionMH) for host in (148,157)))
    assert all(row['density_requests']==4 and row['critic_backend']=='prefill_choices' for row in rows)
    out=dict(passed=True,probes=rows,benchmark_reward_claim=False)
    path=Path('/cpfs01/pnx/power_agent/artifacts/component_reference_native_preflight_20261011.json')
    path.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out))


if __name__=='__main__':asyncio.run(main())
