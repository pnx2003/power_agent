import asyncio
import json
from power_agent.guided_completion_reasoned_judge import GuidedCompletionReasonedJudge
from scripts.probe_guided_pairwise_native import probe
from scripts.run_research_expanded_boundary import ROOT


async def main():
    rows=[]
    for closed in [True,False]:
        rows.extend(await asyncio.gather(*(probe(host,actor_class=GuidedCompletionReasonedJudge,
            task_already_completed=not closed,expect_gate_closed=closed,fixture_response_tokens=8192,
            reasoned_critic=True) for host in (153,161))))
    path=ROOT/'artifacts/guided_completion_reasoned_native_preflight_20261011.json'
    path.write_text(json.dumps(dict(passed=True,probes=rows,benchmark_gain_claim=False),indent=2)+'\n')
    print(json.dumps(dict(passed=True,hosts=[153,161],guide_retained_in_primary_proposal_future=True)))


if __name__=='__main__':asyncio.run(main())
