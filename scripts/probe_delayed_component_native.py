import asyncio
import json
from pathlib import Path

from power_agent.delayed_component_action_mh import DelayedComponentActionMH
from scripts.probe_base_reference_action_mh import probe
from scripts.run_research_expanded_boundary import service


async def main():
    specs = [(h,*service(h)) for h in (153,161)]
    rows = await asyncio.gather(*(probe(host,model,tokenizer,
        actor_class=DelayedComponentActionMH) for host,model,tokenizer in specs))
    assert all(r['critic_backend']=='prefill_choices' for r in rows)
    out = dict(passed=True,probes=rows,benchmark_reward_claim=False)
    path = Path('/cpfs01/pnx/power_agent/artifacts/delayed_component_native_preflight_20261011.json')
    path.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(dict(passed=True,hosts=[r['host'] for r in rows])))


if __name__ == '__main__':asyncio.run(main())
