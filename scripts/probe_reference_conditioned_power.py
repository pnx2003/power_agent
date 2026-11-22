"""Small actual-endpoint p/q probe; not a benchmark performance experiment."""

import asyncio
import json
import math
from pathlib import Path

from power_agent.reference_conditioned_token_power import ReferenceConditionedTokenPower
from scripts.run_tb21_v75_cost_aware_token_power import build_config


async def probe(host,temperature):
    config=build_config(temperature,api_base=f'http://109.22.128.{host}:18600/v1')
    spec=config.agents[0]
    agent=ReferenceConditionedTokenPower(logs_dir=Path(f'artifacts/reference_probe_remote{host}'),
        model_name=spec.model_name,reference_index_path='data/public_terminal_references_20261005/reference_index.json',
        reference_mode='same_task',reference_max_chars=4096,**spec.kwargs)
    instruction=Path('/cpfs01/pnx/terminal-bench-2-1/tasks/bn-fit-modify/instruction.md').read_text()
    guide,selected=agent._reference_context.select(instruction)
    assert selected[0]['task_name']=='bn-fit-modify' and selected[0]['same_task']
    prompt='Given the task and reference, return only a concise plan in JSON. Execute no commands.\n'+instruction+guide
    response=await agent._llm.continue_action_response(prompt=prompt,message_history=[],
        prefix_token_ids=[],prefix_base_logprobs=[],prefix_proposal_logprobs=[],max_new_tokens=64,
        sampling_temperature=temperature,seed=20261076)
    dual=response.extra['dual_logprobs'];p,q=dual['base_logprobs'],dual['proposal_logprobs']
    assert len(p)==len(q)==len(response.completion_token_ids)>0
    assert all(math.isfinite(x) for x in p+q)
    assert dual['base_logprob_source']=='temperature_1_rescore'
    return dict(host=host,temperature=temperature,alpha=agent._fixed_alpha,
        prototype=agent.version(),reference_mode=agent._reference_context.mode,
        selected_references=selected,reference_chars=len(guide),aligned=True,finite=True,
        base_source=dual['base_logprob_source'],usage=response.usage.model_dump(mode='json'),
        scope='64-token endpoint/scoring health check only; no task/container execution or accuracy claim')


async def main():
    results=await asyncio.gather(probe(145,.5),probe(152,.8))
    Path('artifacts/reference_conditioned_native_probes_20261005.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results,indent=2))


if __name__=='__main__':
    asyncio.run(main())
