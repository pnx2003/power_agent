"""Native endpoint check of both target contexts and partial token continuations."""

import asyncio
from datetime import datetime, timezone
import json
import math
from pathlib import Path

from power_agent.experience_token_power import ExperienceTokenPower
from scripts.run_tb21_v77_experience_token_power import build_config


async def probe(host, beta, task):
    config = build_config(beta, [task], api_base=f'http://109.22.128.{host}:18600/v1')
    spec = config.agents[0]
    directory = Path(f'artifacts/v77_native_probe_remote{host}')
    directory.mkdir(exist_ok=True)
    agent = ExperienceTokenPower(logs_dir=directory, model_name=spec.model_name, **spec.kwargs)
    instruction = Path('/cpfs01/pnx/terminal-bench-2-1/tasks', task, 'instruction.md').read_text()
    guide, references = agent._experience_context.select(instruction)
    agent._llm.configure_experience(guide, 1.5, beta)
    prompt = 'Return a concise JSON plan. Execute no commands.\n'+instruction+guide
    a = await agent._llm.continue_action_response(prompt=prompt, message_history=[],
        prefix_token_ids=[], prefix_base_logprobs=[], prefix_proposal_logprobs=[],
        prefix_target_logprobs=[], max_new_tokens=32, sampling_temperature=1., seed=20261077)
    dual = a.extra['dual_logprobs']
    b = await agent._llm.continue_action_response(prompt=prompt, message_history=[],
        prefix_token_ids=a.completion_token_ids, prefix_base_logprobs=dual['base_logprobs'],
        prefix_proposal_logprobs=dual['proposal_logprobs'],
        prefix_target_logprobs=a.extra['target_logprobs'],
        max_new_tokens=32, sampling_temperature=1., seed=20261078)
    assert b.completion_token_ids[:len(a.completion_token_ids)] == a.completion_token_ids
    assert b.extra['target_logprobs'][:len(a.completion_token_ids)] == a.extra['target_logprobs']
    for r in (a,b):
        target = r.extra['target_logprobs']
        assert len(target)==len(r.extra['dual_logprobs']['proposal_logprobs'])==len(r.completion_token_ids)
        assert all(math.isfinite(x) for x in target)
        scores = r.extra['experience_scores']
        memory = scores['new_memory_logprobs']
        original = scores['new_original_logprobs']
        expected = [(1.5-beta)*p+beta*d for p,d in zip(original, memory)] if original else [1.5*d for d in memory]
        assert all(abs(x-y)<1e-9 for x,y in zip(scores['new_target_logprobs'],expected))
        offset = scores['new_token_offset']
        q = r.extra['dual_logprobs']['proposal_logprobs'][offset:]
        discrepancy = dict(host=host,offset=offset,max_abs=max(abs(x-y) for x,y in zip(q,memory)),
            mean_abs=sum(abs(x-y) for x,y in zip(q,memory))/len(q),
            sum_difference=sum(q)-sum(memory),
            examples=[dict(token_id=tid,q=x,p_memory=y) for tid,x,y in
                zip(r.completion_token_ids[offset:offset+8],q[:8],memory[:8])])
        print(json.dumps(dict(native_probability_discrepancy=discrepancy)),flush=True)
        assert discrepancy['max_abs'] == 0
    return dict(host=host, beta=beta, task=task, guide_chars=len(guide), references=references,
        aligned=True, finite=True, prefix_reused=True, target_identity_verified=True,
        original_score_requested=b.extra['experience_scores']['original_score_requested'],
        temperature1_native_score_discrepancy=discrepancy,
        usage=[r.usage.model_dump(mode='json') for r in (a,b)],
        scope='64-token native implementation check, not a TB accuracy result')


async def main():
    results = await asyncio.gather(probe(145, 1.5, 'compile-compcert'),
                                   probe(152, .75, 'bn-fit-modify'))
    report = dict(at=datetime.now(timezone.utc).isoformat(), probes=results)
    Path('artifacts/v77_native_probes_20261005.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    asyncio.run(main())
