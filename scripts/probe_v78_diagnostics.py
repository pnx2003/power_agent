"""Native endpoint preflight with synthetic requirements, not benchmark answers."""

import asyncio
from datetime import datetime, timezone
import json
import math
from pathlib import Path

from power_agent.diagnostic_experience_power import DiagnosticExperiencePower, _json_call
from power_agent.power_review import REVIEW_SYSTEM
from scripts.run_tb21_v78_diagnostics import build_config


async def probe(host):
    spec = build_config('feedback', host).agents[0]
    directory = Path(f'artifacts/v78_preflight_remote{host}')
    directory.mkdir(parents=True, exist_ok=True)
    agent = DiagnosticExperiencePower(logs_dir=directory, model_name=spec.model_name, **spec.kwargs)
    model = agent._llm
    response = await model.continue_action_response(prompt='Return JSON with commands=[] and task_complete=false.',
        message_history=[], prefix_token_ids=[], prefix_proposal_logprobs=[], prefix_base_logprobs=[],
        prefix_target_logprobs=[], max_new_tokens=32, sampling_temperature=1., seed=20261078)
    assert len(response.completion_token_ids) == len(response.extra['target_logprobs'])
    assert all(math.isfinite(p) for p in response.extra['target_logprobs'])
    assert agent.returned_budget.used == len(response.completion_token_ids)
    payload = dict(task='Write the integer 2 to /app/answer.txt.', semantic_contract={},
        candidate=dict(candidate_id='synthetic', declared_complete=True, total_turns=1,
            action_ledger=[dict(step=1, commands="echo 3 > /app/answer.txt; cat /app/answer.txt", output='3')],
            detailed_steps=[dict(step=1, commands="echo 3 > /app/answer.txt; cat /app/answer.txt", output='3')]))
    review, usage = await _json_call(model, REVIEW_SYSTEM, payload,
        seed=20261078, timeout=120, max_tokens=1024)
    assert review['status'] == 'needs_work' and review['findings']
    agent.returned_budget.charge(int(usage.get('completion_tokens', 0)))
    return dict(host=host, actor_tokens=response.usage.completion_tokens,
        review_tokens=usage.get('completion_tokens', 0), review_status=review['status'],
        aligned_native_scores=True, combined_tokens=agent.returned_budget.used)


async def main():
    rows = await asyncio.gather(probe(145), probe(152))
    report = dict(at=datetime.now(timezone.utc).isoformat(), probes=rows,
                  scope='native scoring/budget/reviewer availability, not performance evaluation')
    Path('artifacts/v78_native_preflight_20261006.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    asyncio.run(main())
