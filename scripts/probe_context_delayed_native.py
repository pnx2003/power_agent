import asyncio
import json
from pathlib import Path

from power_agent.context_delayed_action_mh import ContextDelayedActionMH
from scripts.probe_base_reference_action_mh import probe
from scripts.run_research_expanded_boundary import service


async def main():
    specs=[(h,*service(h)) for h in (153,161)]
    rows=await asyncio.gather(*(probe(host,model,tokenizer,actor_class=ContextDelayedActionMH) for host,model,tokenizer in specs))
    assert all(r['critic_backend']=='prefill_choices' for r in rows)
    path=Path('/cpfs01/pnx/power_agent/artifacts/context_delayed_native_preflight_20261011.json')
    path.write_text(json.dumps(dict(passed=True,probes=rows,benchmark_gain_claim=False),indent=2)+'\n')
    print(json.dumps(dict(passed=True,hosts=[r['host'] for r in rows])))


if __name__=='__main__':asyncio.run(main())
