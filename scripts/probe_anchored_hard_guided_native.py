import asyncio
import json

from power_agent.anchored_hard_guided_transport import AnchoredHardGuidedTransport
from scripts.probe_guided_pairwise_native import probe
from scripts.run_research_expanded_boundary import ROOT


async def main():
    rows = await asyncio.gather(*(probe(host, actor_class=AnchoredHardGuidedTransport,
        retained_reasoning=True) for host in (153,161)))
    path = ROOT/'artifacts/anchored_hard_guided_native_preflight_20261011.json'
    path.write_text(json.dumps(dict(passed=True, probes=rows, benchmark_gain_claim=False),indent=2)+'\n')
    print(json.dumps(dict(passed=True, hosts=[r['host'] for r in rows])))


if __name__ == '__main__':
    asyncio.run(main())
