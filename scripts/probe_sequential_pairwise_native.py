import asyncio
import json
from pathlib import Path

from power_agent.sequential_pairwise_action_transport import SequentialPairwiseActionTransport
from scripts.probe_base_reference_action_mh import probe
from scripts.run_research_expanded_boundary import service


async def main():
    specs = [(host, *service(host)) for host in (153, 161)]
    rows = await asyncio.gather(*(probe(host, model, tokenizer,
        actor_class=SequentialPairwiseActionTransport, expected_critic_requests=2)
        for host, model, tokenizer in specs))
    path = Path('/cpfs01/pnx/power_agent/artifacts/sequential_pairwise_native_preflight_20261011.json')
    path.write_text(json.dumps(dict(passed=True, probes=rows,
        critic_echo_rows=2, critic_http_requests=2, benchmark_gain_claim=False), indent=2)+'\n')
    print(json.dumps(dict(passed=True, hosts=[row['host'] for row in rows])))


if __name__ == '__main__':
    asyncio.run(main())
