import asyncio
import json
from pathlib import Path

from power_agent.pairwise_action_transport import PairwiseActionTransport
from scripts.probe_base_reference_action_mh import probe
from scripts.run_research_expanded_boundary import service


async def main():
    specs = [(host, *service(host)) for host in (153, 161)]
    rows = await asyncio.gather(*(probe(host, model, tokenizer,
        actor_class=PairwiseActionTransport) for host, model, tokenizer in specs))
    assert all(row['critic_backend'] == 'prefill_choices' for row in rows)
    assert all(row['critic_requests'] == 1 for row in rows)
    path = Path('/cpfs01/pnx/power_agent/artifacts/pairwise_transport_native_preflight_20261011.json')
    path.write_text(json.dumps(dict(passed=True, probes=rows,
        pair_critic_echo_rows=2, unary_pair_critic_echo_rows=4,
        global_scalar_potential_assumed=False, benchmark_gain_claim=False), indent=2)+'\n')
    print(json.dumps(dict(passed=True, hosts=[row['host'] for row in rows])))


if __name__ == '__main__':
    asyncio.run(main())
