"""Read the full archived public feedback with the frozen recovery retriever."""
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path('/cpfs01/pnx/power_agent')
SOURCE = ROOT / 'artifacts/tb21_full80k_source_qwen35_round90_20261014'
sys.path[:0] = [str(SOURCE), str(ROOT), '/cpfs01/pnx/terminal-bench-2-1']
os.environ['LITELLM_LOCAL_MODEL_COST_MAP'] = 'True'
from power_agent.semantic_repair_sampling_round77 import VerifiedRecoveryMemory
from power_agent.public_repair_memory_round71 import error_classes

AUDIT = ROOT / 'artifacts/qwen35_trajectory_audit_progress_20261014_1208.json'
OUTPUT = ROOT / 'artifacts/qwen35_error_trigger_audit_round96_20261014.json'


def indicators(feedback):
    names = []
    if re.search(r'^\s*AssertionError:', feedback, re.MULTILINE):
        names.append('assertion_failure_text')
    if re.search(r'Segmentation fault|the monitored command dumped core', feedback):
        names.append('segfault_or_core_dump_text')
    return names


def main():
    audit = json.loads(AUDIT.read_text())
    memory = VerifiedRecoveryMemory(SOURCE / 'repair_memory.json')
    states, examples = [], []
    mh_generations = {}
    for event in audit['MH_events']:
        mh_generations.setdefault(event['task'], set()).add(event['generation'])
    for pair in audit['pairs']:
        task = pair['task']
        instruction = (SOURCE / 'task_public_inputs' / task / 'instruction.md').read_text()
        journal = Path(pair['method_outcome']).parent / 'agent/cumulative_mcmc_events.jsonl'
        samples = [r for line in journal.read_text().splitlines()
                   if (r := json.loads(line)).get('event') == 'sample']
        for index, sample in enumerate(samples):
            feedback = sample['terminal_output']
            types = sorted(error_classes(feedback))
            core = indicators(feedback)
            cases = memory.retrieve(instruction, feedback) if types else []
            has_next = index + 1 < len(samples)
            next_id = samples[index + 1]['sample_id'] if has_next else None
            record = dict(task=task, sample_id=sample['sample_id'],
                          recognized_error_classes=types, public_core_failure_text=core,
                          frozen_retrieved_cases=len(cases), next_executed_sample=has_next,
                          next_sample_id=next_id,
                          recorded_MH_on_next_executed_sample=has_next and next_id in mh_generations.get(task, set()),
                          detector_blind_to_core_text=bool(core) and not types)
            states.append(record)
            if record['detector_blind_to_core_text']:
                examples.append(dict(**record, feedback_excerpt=feedback[-1000:]))
    core = [s for s in states if s['public_core_failure_text']]
    blind = [s for s in core if s['detector_blind_to_core_text']]
    recognized = [s for s in states if s['recognized_error_classes']]
    report = dict(at=datetime.now(timezone.utc).isoformat(), source_audit=str(AUDIT),
        frozen_source=str(SOURCE), paired_tasks=len(audit['pairs']), model_calls=0,
        full_public_feedbacks=len(states), recognized_error_feedbacks=len(recognized),
        recognized_feedbacks_with_examples=sum(s['frozen_retrieved_cases'] > 0 for s in recognized),
        core_failure_text_feedbacks=len(core), core_failure_text_without_recognized_error=len(blind),
        blind_feedbacks_followed_by_another_executed_sample=sum(s['next_executed_sample'] for s in blind),
        blind_feedbacks_followed_by_recorded_MH=sum(s['recorded_MH_on_next_executed_sample'] for s in blind),
        blind_text_counts=dict(Counter(name for s in blind for name in s['public_core_failure_text'])),
        limits=['Text indicators can include an echoed command; these counts are not independently validated crash/functional-failure rates.',
                'Retrieval availability is measured, not actual MH admission: completion confirmation and other controller conditions also apply.',
                'This is the already graded 35-task cohort; no live trajectory mutation, hidden test input, model call or method update.'],
        states=states, blind_examples=examples)
    OUTPUT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k not in ['states', 'blind_examples']}), flush=True)


if __name__ == '__main__':
    main()
