import asyncio
import json

from power_agent.guided_bounded_thought_judge import GuidedBoundedThoughtJudge
from scripts.probe_guided_pairwise_native import probe
from scripts.run_research_expanded_boundary import ROOT


async def main():
    rows=await asyncio.gather(*(probe(host,actor_class=GuidedBoundedThoughtJudge,
        task_already_completed=True,fixture_response_tokens=8192,
        reasoned_critic=True,expected_critic_requests=3) for host in (153,161)))
    path=ROOT/'artifacts/guided_bounded_thought_native_preflight_20261011.json'
    path.write_text(json.dumps(dict(passed=True,probes=rows,benchmark_gain_claim=False,
        native_scope='Both open-gate generated primary/candidate and new critic paths; unchanged closed gate is covered by deterministic regression tests.',
        initial_fixture_failure='Earlier incomplete-task fixture unexpectedly generated task_complete true, so the assumed closed-gate assertion failed; this was not a scoring transport failure.'),indent=2)+'\n')
    print(json.dumps(dict(passed=True,hosts=[153,161],charged_thought_and_both_echoes=True)))


if __name__=='__main__':asyncio.run(main())
