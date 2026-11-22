import asyncio
import json
from functools import partial
from pathlib import Path

from power_agent.scheduled_soft_action_mh import ScheduledSoftActionMH
from scripts.probe_base_reference_action_mh import probe
from scripts.run_research_expanded_boundary import service


async def main():
    specs = [(host, *service(host)) for host in (153, 161)]
    rows = await asyncio.gather(*(probe(host, model, tokenizer,
        actor_class=partial(ScheduledSoftActionMH, mh_min_observed_turns=0,
                            reference_value_tilt='exponential_mean'))
        for host, model, tokenizer in specs))
    assert all(row['critic_backend'] == 'prefill_choices' for row in rows)
    path = Path('/cpfs01/pnx/power_agent/artifacts/scheduled_soft_native_preflight_20261011.json')
    path.write_text(json.dumps(dict(passed=True, probes=rows, benchmark_gain_claim=False), indent=2)+'\n')
    print(json.dumps(dict(passed=True, hosts=[row['host'] for row in rows])))


if __name__ == '__main__':
    asyncio.run(main())
