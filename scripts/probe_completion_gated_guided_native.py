import asyncio
import json

from power_agent.completion_gated_guided_transport import CompletionGatedGuidedTransport
from scripts.probe_guided_pairwise_native import probe
from scripts.run_research_expanded_boundary import ROOT


async def main():
    rows=[]
    for closed in [True,False]:
        group=await asyncio.gather(*(probe(host, actor_class=CompletionGatedGuidedTransport,
            task_already_completed=not closed,expect_gate_closed=closed) for host in (153,161)))
        for row in group:
            row['completion_gate_open']=not closed
        rows.extend(group)
    path=ROOT/'artifacts/completion_gated_guided_native_preflight_20261011.json'
    path.write_text(json.dumps(dict(passed=True,probes=rows,benchmark_gain_claim=False),indent=2)+'\n')
    print(json.dumps(dict(passed=True,hosts=[153,161],gate_open_and_closed_verified=True)))


if __name__=='__main__':
    asyncio.run(main())
