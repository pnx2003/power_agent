"""Recover complete lesson objects from already paid extractions; no new model calls."""

import json
import re

from scripts.compile_training_experiences import (
    DATA, OUTPUT, TASKS, InstructionExperienceRetriever, load_selected_traces, save,
)


def extract(raw):
    decoder = json.JSONDecoder()
    objects = []
    for match in re.finditer(r'\{\s*"lessons"\s*:', raw):
        try:
            obj, _ = decoder.raw_decode(raw[match.start():])
        except json.JSONDecodeError:
            continue
        if 'transfer_confidence' in obj:
            objects.append(obj)
    return objects[-1] if objects else None


def main():
    retriever = InstructionExperienceRetriever([DATA/'reference_index.json', DATA/'supplemental_reference_index.json'])
    records = {r['task']: r for r in json.loads(OUTPUT.read_text())['records']}
    selected = {task: retriever.retrieve(r['instruction']) for task, r in records.items()}
    traces = load_selected_traces(selected)
    recovered = 0
    for task, record in records.items():
        if record['guide']:
            continue
        raw_path = DATA/f'compiler_raw_{task}.json'
        raw = json.loads(raw_path.read_text())['raw'] if raw_path.exists() else record['raw_extraction']
        extracted = extract(raw)
        if extracted is None:
            continue
        lessons = []
        cases = selected[task]
        for lesson in extracted['lessons']:
            case_id = lesson.get('case_id')
            quote = lesson.get('evidence_quote', '').strip()
            if not isinstance(case_id, int) or not 1 <= case_id <= len(cases) or len(quote) < 20:
                continue
            loc = cases[case_id-1]['trajectory']
            if ' '.join(quote.split()) in ' '.join(traces[(loc['file'], loc['row'])].split()):
                lessons.append(lesson)
        if not lessons:
            continue
        chosen = {s['case_id'] for s in lessons}
        references = [dict(task_name=r['task_name'], source=r['source'], quality=r['quality'],
            trajectory=r['trajectory'], same_task=False, retrieval_score=r['retrieval_score'])
            for i, r in enumerate(cases) if i+1 in chosen]
        record.update(guide='\n'.join(f"{s['condition']}: {s['action']}" for s in lessons)[:4200],
            references=references, grounded_lessons=lessons, raw_extraction=raw,
            recovered_from_complete_offline_json=True)
        recovered += 1
    save(records)
    print(json.dumps(dict(tasks=len(records), recovered=recovered,
                          nonempty=sum(bool(r['guide']) for r in records.values()))))


if __name__ == '__main__':
    main()
