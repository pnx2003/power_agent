"""Small live generation/base-rescore health probes, not accuracy tests."""

import asyncio
import json
import math
from pathlib import Path

from power_agent.executable_token_power import ExecutableTokenPower
from scripts.run_tb21_v74_executable_token_power import build_config


async def probe(host, alpha):
    config = build_config(alpha, api_base=f'http://109.22.128.{host}:18600/v1')
    a = config.agents[0]
    directory = Path(f'artifacts/v74_probe_remote{host}')
    directory.mkdir(exist_ok=True)
    agent = ExecutableTokenPower(logs_dir=directory, model_name=a.model_name, **a.kwargs)
    response = await agent._llm.continue_action_response(
        prompt='Return JSON with analysis, plan, commands (empty array), and task_complete=true. What is 17+28?',
        message_history=[], prefix_token_ids=[], prefix_proposal_logprobs=[],
        prefix_base_logprobs=[], max_new_tokens=64, sampling_temperature=.8, seed=20261074)
    dual = response.extra['dual_logprobs']
    q, p = dual['proposal_logprobs'], dual['base_logprobs']
    aligned = len(response.completion_token_ids) == len(q) == len(p) > 0
    finite = all(math.isfinite(v) for v in q + p)
    assert aligned and finite
    assert dual['base_logprob_source'] == 'temperature_1_rescore'
    return dict(host=host, alpha=alpha, temperature=.8,
                tokens=len(p), aligned=aligned, finite=finite,
                base_source=dual['base_logprob_source'], transition_cache_size=agent._transition_cache_size,
                context_limit=agent._llm.max_input_tokens, output_limit=agent._llm.max_tokens,
                usage=response.usage.model_dump(mode='json'))


async def main():
    results = await asyncio.gather(probe(145, 2.), probe(152, 1.25))
    Path('artifacts/v74_native_probes_20261004.json').write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    asyncio.run(main())
