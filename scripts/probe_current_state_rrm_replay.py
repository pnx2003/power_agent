"""Suffix-critic native replay, retaining the original full actor history."""
import asyncio
from datetime import datetime,timezone
import json

from power_agent.current_state_rrm_feedback_guide import CurrentStateRRMFeedbackGuide
from scripts.probe_public_rrm_feedback_replay import probe
from scripts.probe_repair_conditioned_public_replay import source_state
from scripts.run_research_expanded_boundary import ROOT


async def main():
    manifest=json.loads((ROOT/'artifacts/research_expanded_boundary_launch_20261011.json').read_text())
    source,payload,_=source_state(manifest)
    rows=await asyncio.gather(*(probe(h,manifest,payload,CurrentStateRRMFeedbackGuide,
        'current_state_rrm_feedback_replay') for h in [153,161]),return_exceptions=True)
    out=dict(at=datetime.now(timezone.utc).isoformat(),source_job=source['job'],
        probes=[r if isinstance(r,dict) else dict(error_type=type(r).__name__) for r in rows],
        valid_protocol=all(isinstance(r,dict) and r['selected_reconsideration'] and r['future_guide_restored'] for r in rows),
        critic_suffix_messages=4,full_actor_history_preserved=True,hidden_verifier_input=False,
        benchmark_queued=False,commands_executed=False,benchmark_gain_claim=False,
        scope='One retrospective public Q36 state, also replayed on Q35. Trimming can discard useful evidence; no sufficiency assumption or counterfactual reward.')
    (ROOT/'artifacts/current_state_rrm_native_replay_20261011.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out),flush=True)


if __name__=='__main__':asyncio.run(main())
