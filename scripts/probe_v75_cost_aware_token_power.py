"""Live token generation and T=1 base rescoring with the actual v75 config."""

import asyncio
import json
import math
from pathlib import Path

from power_agent.cost_aware_token_power import CostAwareTokenPower
from scripts.run_tb21_v75_cost_aware_token_power import build_config


async def probe(host,temperature):
    a=build_config(temperature,api_base=f'http://109.22.128.{host}:18600/v1').agents[0]
    directory=Path(f'artifacts/v75_probe_remote{host}')
    directory.mkdir(exist_ok=True)
    agent=CostAwareTokenPower(logs_dir=directory,model_name=a.model_name,**a.kwargs)
    response=await agent._llm.continue_action_response(
        prompt='Return JSON with analysis, plan, commands (empty array), and task_complete=true. What is 17+28?',
        message_history=[],prefix_token_ids=[],prefix_proposal_logprobs=[],prefix_base_logprobs=[],
        max_new_tokens=64,sampling_temperature=temperature,seed=20261075)
    dual=response.extra['dual_logprobs'];q,p=dual['proposal_logprobs'],dual['base_logprobs']
    assert len(response.completion_token_ids)==len(q)==len(p)>0
    assert all(math.isfinite(v) for v in q+p)
    assert dual['base_logprob_source']=='temperature_1_rescore'
    return dict(host=host,alpha=agent._fixed_alpha,temperature=temperature,tokens=len(p),
        aligned=True,finite=True,base_source=dual['base_logprob_source'],
        context_limit=agent._llm.max_input_tokens,output_limit=agent._llm.max_tokens,
        transition_cache_size=agent._transition_cache_size,usage=response.usage.model_dump(mode='json'))


async def main():
    results=await asyncio.gather(probe(145,.5),probe(152,.8))
    Path('artifacts/v75_native_probes_20261004.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results,indent=2))


if __name__=='__main__':
    asyncio.run(main())
