"""Fetch predeclared executable public tasks without benchmark labels."""
import argparse
import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path

from harbor.registry.client.package import PackageDatasetClient
from harbor.tasks.client import TaskClient
from harbor.models.task.task import Task
from power_agent.reference_context import normalized

ROOT = Path('/cpfs01/pnx/power_agent')
OUTPUT = ROOT/'artifacts/tmax_executable_training_source_20261011.json'
TASK_ROOT = ROOT/'data/tmax_executable_training_tasks_20261011'
DATASET = 'tmax/TMax-15K-Harbor@latest'


async def main(args):
    output = OUTPUT if args.cohort is None else ROOT/'artifacts'/f'tmax_executable_{args.cohort}_source_20261011.json'
    task_root = TASK_ROOT if args.cohort is None else ROOT/'data'/f'tmax_executable_{args.cohort}_tasks_20261011'
    for name in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy'):
        os.environ.pop(name, None)
    metadata = await PackageDatasetClient().get_dataset_metadata(DATASET)
    selected = sorted(metadata.task_ids, key=lambda item: item.name)[:args.count]
    record = dict(at=datetime.now(timezone.utc).isoformat(),
        source='https://hub.harborframework.com/datasets/tmax/TMax-15K-Harbor/latest',
        resolved_public_task_count=len(metadata.task_ids),
        candidate_selection=f'First {args.count} task names sorted lexicographically, fixed before instruction, verifier or reward review; source feasibility audit only.',
        candidate_names=[item.name for item in selected], proxy_environment_unset=True,
        actor_calls=0, hidden_rewards_reviewed=False, download_started=True)
    output.write_text(json.dumps(record, indent=2)+'\n')
    result = await TaskClient().download_tasks(selected, output_dir=task_root, export=True)
    benchmark = {p.parent.name: normalized(p.read_text())
                 for p in Path('/cpfs01/pnx/terminal-bench-2-1/tasks').glob('*/instruction.md')}
    tasks = []
    for path in result.paths:
        task = Task(path)
        instruction = normalized(task.instruction)
        exact = [name for name, text in benchmark.items() if instruction == text]
        contained = [name for name, text in benchmark.items()
                     if min(len(instruction), len(text)) > 80 and (text in instruction or instruction in text)]
        dockerfile = path/'environment/Dockerfile'
        tasks.append(dict(name=path.name, path=str(path),
            official_agent_sec=task.config.agent.timeout_sec,
            official_verifier_sec=task.config.verifier.timeout_sec,
            has_steps=task.has_steps,
            exact_tb21_instruction_overlap=exact,
            contained_tb21_instruction_overlap=contained,
            environment_image=task.config.environment.docker_image,
            dockerfile_exists=dockerfile.exists(),
            public_instruction_chars=len(task.instruction)))
    record.update(download_completed=True, downloaded_paths=[str(p) for p in result.paths], tasks=tasks,
        download_time_sec=result.total_time_sec,
        decontamination_scope='Exact/contained normalized instruction checks only; no semantic or full-corpus independence proof.',
        next_step='Read original public environment source and validate native build/restore before collecting guide rollouts. No task reward is used for candidate selection.')
    output.write_text(json.dumps(record, indent=2)+'\n')
    print(json.dumps(record))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--count',type=int,default=3)
    parser.add_argument('--cohort')
    asyncio.run(main(parser.parse_args()))
