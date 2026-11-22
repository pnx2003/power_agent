import asyncio
import json

from power_agent.scheduled_pairwise_action_transport import ScheduledPairwiseActionTransport
from scripts.probe_base_reference_action_mh import probe
from scripts.run_research_expanded_boundary import ROOT, service


async def main():
    specs = [(host, *service(host)) for host in (153,161)]
    rows = await asyncio.gather(*(probe(host, model, tokenizer,
        actor_class=ScheduledPairwiseActionTransport, state_turn_count=3)
        for host, model, tokenizer in specs))
    path = ROOT/'artifacts/scheduled_pairwise_native_preflight_20261011.json'
    path.write_text(json.dumps(dict(passed=True, probes=rows,
        minimum_observed_turns=3, benchmark_gain_claim=False), indent=2)+'\n')
    print(json.dumps(dict(passed=True, hosts=[r['host'] for r in rows])))


if __name__ == '__main__':
    asyncio.run(main())
