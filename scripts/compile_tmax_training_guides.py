"""Reuse the original guide compiler in an isolated, instruction-only workspace."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import shutil

from scripts import compile_training_experiences as compiler

ROOT = Path('/cpfs01/pnx/power_agent')
DATA = ROOT/'data/tmax_training_guide_compile_20261011'


async def main(args):
    data = ROOT/f'data/tmax_{args.cohort}_guide_compile_20261011' if args.cohort else DATA
    tasks = ROOT/f'data/tmax_executable_{args.cohort}_tasks_20261011' if args.cohort else ROOT/'data/tmax_executable_training_tasks_20261011'
    for name in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy'):
        os.environ.pop(name, None)
    data.mkdir(exist_ok=True)
    original_data = compiler.DATA
    for name in ('reference_index.json','supplemental_reference_index.json'):
        shutil.copyfile(original_data/name, data/name)
    compiler.DATA = data
    compiler.TASKS = tasks
    compiler.OUTPUT = data/'compiled_experiences.json'
    if args.reuse_original_three and not compiler.OUTPUT.exists():
        original = DATA/'compiled_experiences.json'
        existing = json.loads(original.read_text())
        for row in existing['records']:
            task = row['task']
            old = ROOT/'data/tmax_executable_training_tasks_20261011'/task/'instruction.md'
            new = tasks/task/'instruction.md'
            if old.read_bytes() != new.read_bytes():
                raise ValueError(f'Changed public instruction: {task}')
        compiler.OUTPUT.write_text(json.dumps(existing,indent=2)+'\n')
    await compiler.compile_all(args)
    result = json.loads(compiler.OUTPUT.read_text())
    report = dict(source='scripts/compile_training_experiences.py',
        task_source=str(tasks),
        compiled_output=str(compiler.OUTPUT),
        compiler_hosts=args.hosts, completed_tasks=len(result['records']),
        unchanged_original_indices=True, actor_calls=0,
        task_information_used='public instruction only, no current environment or verifier or task solution',
        historical_source='Existing independently sourced training traces, original exact/contained cross-task exclusion and grounded evidence-quote checks.',
        budget='Original <=2048 output-token compiler per task; no empty-memory retry.',
        cache_usage_note='Original compiler defaults missing cached_tokens to zero; these fields do not establish cache availability or billed cost.',
        complete_records=[dict(task=row['task'],guide_chars=len(row['guide']),
            references=len(row['references']),usage=row['usage']) for row in result['records']])
    report['reused_original_three'] = args.reuse_original_three
    name = f'tmax_{args.cohort}_guide_compile_20261011.json' if args.cohort else 'tmax_training_guide_compile_20261011.json'
    (ROOT/'artifacts'/name).write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hosts',type=int,nargs='+',default=[148])
    parser.add_argument('--concurrency-per-host',type=int,default=2)
    parser.add_argument('--cohort')
    parser.add_argument('--reuse-original-three',action='store_true')
    parser.set_defaults(retry_empty=False)
    asyncio.run(main(parser.parse_args()))
