"""Cheap native scoring probe using independent training references on both hosts."""

import asyncio
from datetime import datetime, timezone
import json
import math
from pathlib import Path

from power_agent.training_reference_token_power import TrainingReferenceTokenPower
from power_agent.training_trajectory_memory import TrainingTrajectoryContext
from scripts.run_tb21_training_reference_power import INDEX, build_config


TASK_ROOT = Path('/cpfs01/pnx/terminal-bench-2-1/tasks')


def retrieval_audit():
    context = TrainingTrajectoryContext(INDEX)
    rows = []
    for path in sorted(TASK_ROOT.glob('*/instruction.md')):
        instruction = path.read_text()
        guide, selected = context.select(instruction)
        rows.append(dict(task=path.parent.name, reference_chars=len(guide),
                         references=selected))
    report = dict(at=datetime.now(timezone.utc).isoformat(), tasks=len(rows),
                  memory_source=INDEX, rows=rows,
                  scope='Instruction-only retrieval coverage, not a performance evaluation')
    Path('artifacts/training_reference_retrieval_20261005.json').write_text(json.dumps(report, indent=2)+'\n')
    return report


async def probe(host, temperature, task):
    config = build_config(temperature, api_base=f'http://109.22.128.{host}:18600/v1')
    spec = config.agents[0]
    agent = TrainingReferenceTokenPower(logs_dir=Path(f'artifacts/training_reference_probe_remote{host}'),
                                       model_name=spec.model_name, **spec.kwargs)
    instruction = TASK_ROOT.joinpath(task, 'instruction.md').read_text()
    guide, selected = agent._reference_context.select(instruction)
    assert selected and all(not r['same_task'] for r in selected)
    prompt = ('Given the task and historical training examples, return only a concise plan in JSON. '
              'Execute no commands.\n'+instruction+guide)
    response = await agent._llm.continue_action_response(prompt=prompt, message_history=[],
        prefix_token_ids=[], prefix_base_logprobs=[], prefix_proposal_logprobs=[], max_new_tokens=64,
        sampling_temperature=temperature, seed=20261076)
    dual = response.extra['dual_logprobs']
    p, q = dual['base_logprobs'], dual['proposal_logprobs']
    assert len(p) == len(q) == len(response.completion_token_ids) > 0
    assert all(math.isfinite(x) for x in p+q)
    assert dual['base_logprob_source'] == 'temperature_1_rescore'
    return dict(host=host, temperature=temperature, task=task, prototype=agent.version(),
                memory_source=INDEX, selected_references=selected, reference_chars=len(guide),
                aligned=True, finite=True, base_source=dual['base_logprob_source'],
                usage=response.usage.model_dump(mode='json'),
                scope='64-token scoring/context health check, no task execution or accuracy result')


async def main():
    retrieval = retrieval_audit()
    results = await asyncio.gather(probe(145, .5, 'compile-compcert'),
                                   probe(152, .8, 'bn-fit-modify'))
    Path('artifacts/training_reference_native_probes_20261005.json').write_text(json.dumps(results, indent=2)+'\n')
    print(json.dumps(dict(retrieval_tasks=retrieval['tasks'], probes=results), indent=2))


if __name__ == '__main__':
    asyncio.run(main())
