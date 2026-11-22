"""One offline procedural-memory call per task, without benchmark trajectories or rewards."""

import argparse
import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import pyarrow.parquet as pq
from tokenizers import Tokenizer
import httpx

from power_agent.compiled_training_experience import InstructionExperienceRetriever
from power_agent.training_trajectory_memory import excerpt, transitions
from research.sampling.power_sampling import render_qwen_chat


ROOT = Path('/cpfs01/pnx/power_agent')
DATA = ROOT/'data/terminal_training_trajectories_20261005'
TASKS = Path('/cpfs01/pnx/terminal-bench-2-1/tasks')
OUTPUT = DATA/'compiled_experiences_v77_20261005.json'
SYSTEM = '''Extract transferable procedural experience for a new terminal task from historical
training interactions. You see the new instruction, never its environment or solution.
Choose only relevant supplied cases. Derive concise actionable advice supported by their
decisions, errors and observed feedback. Include useful recovery or verification steps;
discard irrelevant techniques. Do not copy past task paths, artifacts, outputs or completion
claims. Do not solve the new task, invent current environment facts, or claim access to its
tests. Prioritize requirements that are easy to silently violate. Published SFT completion
markers alone are not proof of success. Do not prescribe an algorithm, impose new input
constraints, or claim an unavailable package/API exists. Focus on conditional process
improvements demonstrated in the supplied interactions. Return JSON only with keys
lessons and transfer_confidence (high, medium, or low). lessons is an array of at most 5
objects, each with condition, action, case_id (integer), evidence_quote (an exact excerpt
of 20 to 180 characters copied from that case's supplied interactions). The condition
describes when the lesson applies; action describes the transferable decision, not a
solution to the new task. Use at most 350 words total across conditions and actions.
If cases provide no useful experience return an empty lessons array.'''


def load_selected_traces(selected):
    needed = {}
    for records in selected.values():
        for record in records:
            loc = record['trajectory']
            needed.setdefault(loc['file'], set()).add(loc['row'])
    traces = {}
    for file, rows in needed.items():
        parquet = pq.ParquetFile(file)
        column = 'messages' if 'messages' in parquet.schema_arrow.names else 'conversations'
        offset = 0
        for batch in parquet.iter_batches(batch_size=32, columns=[column]):
            hits = [r for r in rows if offset <= r < offset+batch.num_rows]
            if hits:
                values = batch.column(0).to_pylist()
                for r in hits:
                    steps, _ = transitions(values[r-offset])
                    # Keep decisions and actual feedback across the trajectory,
                    # including early inspection, recovery and final verification.
                    interesting = sorted(set([0, len(steps)-1]+[
                        i for i, s in enumerate(steps) if s['kind'] in
                        ('recovery', 'verification_action')])) if steps else []
                    if len(interesting) > 8:
                        interesting = interesting[:2]+interesting[-6:]
                    pieces = []
                    for i in interesting:
                        s = steps[i]
                        parts = [f"Step {i}, {s['kind']}"]
                        if s['kind'] == 'recovery':
                            parts.append('Prior feedback: '+excerpt(s['feedback_before'], 400))
                        parts.extend(['Decision: '+excerpt(s['decision'], 650),
                                      'Action: '+excerpt(s['action'], 900),
                                      'Observed feedback: '+excerpt(s['feedback_after'], 500)])
                        pieces.append('\n'.join(parts))
                    traces[(file, r)] = excerpt('\n\n'.join(pieces), 5500)
            offset += batch.num_rows
            if offset > max(rows):
                break
    return traces


async def compile_all(args):
    retriever = InstructionExperienceRetriever([DATA/'reference_index.json',
                                               DATA/'supplemental_reference_index.json'])
    instructions = {p.parent.name: p.read_text() for p in sorted(TASKS.glob('*/instruction.md'))}
    selected = {task: retriever.retrieve(text) for task, text in instructions.items()}
    traces = load_selected_traces(selected)
    config = json.loads((ROOT/'artifacts/v75_remaining73_T08_remote152_config_20261004.json').read_text())
    tokenizer = Tokenizer.from_file(str(Path(config['agents'][0]['kwargs']['llm_kwargs']['tokenizer_path'])/'tokenizer.json'))
    completed = {r['task']: r for r in json.loads(OUTPUT.read_text())['records']} if OUTPUT.exists() else {}
    retry_tasks = {task for task, row in completed.items() if not row['guide']} if args.retry_empty else set()
    semaphores = [asyncio.Semaphore(args.concurrency_per_host) for _ in args.hosts]
    async with httpx.AsyncClient(trust_env=False, timeout=900) as client:
        async def one(index, task):
            if task in completed and task not in retry_tasks:
                return
            host_index = index % len(args.hosts)
            records = selected[task]
            cases = []
            for i, r in enumerate(records):
                loc = r['trajectory']
                cases.append(f"CASE {i+1}\nQuality: {r['quality']}\nPast instruction: " +
                    excerpt(r['instruction'].split('## Recommended Workflow', 1)[0], 2200)+
                    '\nInteractions:\n'+traces[(loc['file'], loc['row'])])
            prompt = 'NEW INSTRUCTION:\n'+instructions[task]+'\n\nTRAINING CASES:\n'+'\n\n'.join(cases)
            system = SYSTEM
            if task in retry_tasks:
                system += ('\nPrevious extraction provided no grounded lessons. Reconsider only actual '
                           'CASE interactions. evidence_quote MUST be copied from a supplied historical '
                           'Decision, Action or Observed feedback, NEVER from NEW INSTRUCTION. '
                           'Do not invent commands or feedback. An empty lessons array is valid.')
            rendered = render_qwen_chat([dict(role='system', content=system),
                                        dict(role='user', content=prompt)])
            # A completed empty thinking prefill keeps this offline extraction
            # call short. It does not change the Agent's reasoning template.
            if not args.retry_empty:
                rendered += '\n</think>\n\n'
            ids = tokenizer.encode(rendered, add_special_tokens=False).ids
            started = time.monotonic()
            async with semaphores[host_index]:
                response = await client.post(f'http://109.22.128.{args.hosts[host_index]}:18600/generate',
                    json=dict(input_ids=ids, sampling_params=dict(max_new_tokens=4096 if args.retry_empty else 2048,
                        temperature=.3, top_p=1., top_k=-1, sampling_seed=20261077+index)))
                response.raise_for_status()
                result = response.json()
            raw = result.get('text', '')
            with (DATA/'compiler_requests.jsonl').open('a') as journal:
                journal.write(json.dumps(dict(task=task, host=args.hosts[host_index],
                    retry_empty=args.retry_empty, usage={k:result.get('meta_info', {}).get(k, 0)
                        for k in ('prompt_tokens','completion_tokens','cached_tokens')},
                    finish_reason=result.get('meta_info', {}).get('finish_reason')))+'\n')
            (DATA/f'compiler_raw_{task}.json').write_text(json.dumps(dict(
                task=task, raw=raw, finish_reason=result.get('meta_info', {}).get('finish_reason'))))
            content = raw.rsplit('</think>', 1)[-1]
            start = content.find('{')
            try:
                extracted, _ = json.JSONDecoder().raw_decode(content[start:])
            except json.JSONDecodeError:
                (DATA/f'compiler_incomplete_{task}.json').write_text(json.dumps(dict(
                    task=task, raw=raw, finish_reason=result.get('meta_info', {}).get('finish_reason'))))
                print(json.dumps(dict(task=task, status='incomplete_extraction_retry_on_next_run')), flush=True)
                return
            lessons = []
            if 'lessons' not in extracted:
                print(json.dumps(dict(task=task, status='no_complete_lesson_object')), flush=True)
                return
            for lesson in extracted['lessons']:
                case_id = lesson.get('case_id')
                if not isinstance(case_id, int):
                    continue
                quote = str(lesson.get('evidence_quote') or '').strip()
                if 1 <= case_id <= len(records) and len(quote) >= 20:
                    loc = records[case_id-1]['trajectory']
                    if ' '.join(quote.split()) in ' '.join(traces[(loc['file'], loc['row'])].split()):
                        lessons.append(lesson)
            chosen = {lesson['case_id'] for lesson in lessons}
            references = [dict(task_name=r['task_name'], source=r['source'], quality=r['quality'],
                trajectory=r['trajectory'], same_task=False, retrieval_score=r['retrieval_score'])
                for i, r in enumerate(records) if i+1 in chosen]
            guide = '\n'.join(f"{s['condition']}: {s['action']}" for s in lessons)[:4200]
            meta = result.get('meta_info', {})
            completed[task] = dict(task=task, instruction=instructions[task], guide=guide,
                references=references, transfer_confidence=extracted.get('transfer_confidence', 'low'),
                grounded_lessons=lessons, extraction_schema='conditional_lessons_v2',
                candidate_task_names=[r['task_name'] for r in records],
                compiler_host=args.hosts[host_index], raw_extraction=raw,
                extraction_with_reasoning=args.retry_empty,
                usage={k:meta.get(k, 0) for k in ('prompt_tokens','completion_tokens','cached_tokens')},
                wall_seconds=time.monotonic()-started)
            save(completed)
            print(json.dumps(dict(task=task, completed=len(completed), guide_chars=len(guide),
                references=len(references), confidence=extracted.get('transfer_confidence', 'low'))), flush=True)
        await asyncio.gather(*(one(i, task) for i, task in enumerate(instructions)))
    save(completed)


def save(completed):
    data = dict(scope='compiled_terminal_training_experience',
                created_at=datetime.now(timezone.utc).isoformat(),
                benchmark_information_used='instruction_only', parameters_updated=False,
                compiler_budget='<=2048-token extraction; <=4096-token reasoning retry for empty memories',
                records=[completed[k] for k in sorted(completed)])
    temporary = OUTPUT.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n')
    temporary.replace(OUTPUT)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hosts', type=int, nargs='+', default=[145, 152])
    parser.add_argument('--concurrency-per-host', type=int, default=2)
    parser.add_argument('--retry-empty', action='store_true')
    asyncio.run(compile_all(parser.parse_args()))
