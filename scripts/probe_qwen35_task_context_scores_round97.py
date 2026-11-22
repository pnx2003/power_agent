"""Idle-only zero-output scorer diagnostic on the five executed candidate pairs.

The sole prompt change adds the public task instruction to the existing scorer.
No task actor, candidate generation, task VM, hidden test, or method update.
"""
import argparse
import asyncio
from datetime import datetime, timezone
import json
import logging
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path('/cpfs01/pnx/power_agent')
SOURCE = ROOT / 'artifacts/tb21_full80k_source_qwen35_round90_20261014'
sys.path[:0] = [str(SOURCE), str(ROOT), '/cpfs01/pnx/terminal-bench-2-1']
os.environ['LITELLM_LOCAL_MODEL_COST_MAP'] = 'True'
from power_agent.full_action_semantic_sampling_round84 import FullActionSemanticLLM
from power_agent.semantic_repair_sampling_round77 import VerifiedRecoveryMemory

API = 'http://127.0.0.1:18610/v1'
OUTPUT = ROOT / 'artifacts/qwen35_task_context_score_probe_round97_20261014.json'
AUDIT = ROOT / 'artifacts/qwen35_trajectory_audit_progress_20261014_1208.json'
REPLAY = ROOT / 'artifacts/qwen35_candidate_replay_round94_20261014'
CASES = [('extract-elf', 25), ('break-filter-js-from-html', 7),
         ('code-from-image', 2), ('custom-memory-heap-crash', 22), ('bn-fit-modify', 54)]


def stamp():
    return datetime.now(timezone.utc).isoformat()


def save(state):
    state['updated_at'] = stamp()
    temporary = OUTPUT.with_suffix('.tmp')
    temporary.write_text(json.dumps(state, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(OUTPUT)


async def idle_observation(model):
    response = await model._client.get(API.removesuffix('/v1') + '/get_load')
    response.raise_for_status()
    loads = response.json()
    requests = sum(v['num_reqs'] for v in loads)
    waiting = sum(v['num_waiting_reqs'] for v in loads)
    if requests or waiting:
        return dict(eligible=False, running_requests=requests, waiting_requests=waiting)
    gpu = await asyncio.to_thread(subprocess.run,
        ['nvidia-smi', '--query-gpu=utilization.gpu', '--format=csv,noheader,nounits'],
        capture_output=True, text=True, check=True)
    values = [int(v.strip()) for v in gpu.stdout.splitlines()]
    return dict(eligible=max(values) <= 45, running_requests=0, waiting_requests=0,
                gpu_utilization_percent=values)


async def main(selected_cases=CASES, repetitions=1):
    if OUTPUT.exists():
        raise RuntimeError('Preserve the existing scorer diagnostic and its physical costs')
    from dotenv import load_dotenv
    from loguru import logger
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for key in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'all_proxy', 'ALL_PROXY'):
        os.environ.pop(key, None)
    logger.remove()
    logger.disable('agentbay')
    logging.basicConfig(level=logging.ERROR)
    for handler in logging.getLogger().handlers:
        handler.setLevel(logging.ERROR)
    audit = json.loads(AUDIT.read_text())
    memory = VerifiedRecoveryMemory(SOURCE / 'repair_memory.json')
    model = FullActionSemanticLLM(model_name='Qwen/Qwen3.5-35B-A3B', api_base=API,
        tokenizer_path='/cpfs01/models/Qwen/Qwen3.5-35B-A3B', alpha=1., proposal_temperature=1.,
        mcmc_steps=0, block_count=1, max_tokens=80000, max_input_tokens=262144,
        request_timeout_sec=30., direct_action_mode=False, action_prefill_mode=False,
        local_prefix_tokens=0, full_action_mh=False)
    model.configure_experience('', 1., 1.)
    state = dict(pid=os.getpid(), phase='waiting_idle_inference', started_at=stamp(),
        fixed_cases=selected_cases, repetitions_per_case=repetitions,
        expected_score_requests=4*len(selected_cases)*repetitions, submitted_score_requests=0,
        returned_score_requests=0, known_physical_input_tokens=0,
        physical_output_tokens=0, task_actors_created=0, task_VMs_created=0,
        positive_output_requests=0, native_generation_cap_if_used=80000,
        per_arm_task_concurrency_modified=False, formal_method_modified=False,
        prompt_change='Only prepend the original public task instruction; same examples, error, full command text, classifier system and YES/NO scoring.',
        classifier_objective_still_error_directed=True, results=[],
        limits=['Retrospectively selected five diagnostic pairs, not an independent performance test.',
                'The criterion remains error-directed modification, not calibrated repair or task success.',
                'Idle is checked before each short zero-output request; an original actor may resume while the request is in flight.',
                'No benchmark-gain or new policy deployment claim.'])
    save(state)
    try:
        for task, generation, repetition in [(t,g,r) for t,g in selected_cases for r in range(repetitions)]:
            pair = next(p for p in audit['pairs'] if p['task'] == task)
            event = next(e for e in audit['MH_events'] if e['task'] == task and e['generation'] == generation)
            journal = Path(pair['method_outcome']).parent / 'agent/cumulative_mcmc_events.jsonl'
            samples = [r for line in journal.read_text().splitlines() if (r := json.loads(line)).get('event') == 'sample']
            position = next(i for i, s in enumerate(samples) if s['sample_id'] == generation)
            feedback = samples[position-1]['terminal_output']
            instruction = (SOURCE / 'task_public_inputs' / task / 'instruction.md').read_text()
            cases = memory.retrieve(instruction, feedback)
            model.repair_feedback = feedback
            yes = model.base_tokenizer.encode('YES', add_special_tokens=False).ids
            no = model.base_tokenizer.encode('NO', add_special_tokens=False).ids
            assert len(yes) == len(no) == 1
            replay = json.loads((REPLAY / f'{task}-g{generation}' / 'result.json').read_text())
            record = dict(task=task, generation=generation, repetition=repetition,
                          historical_B=dict(primary=event['primary_B'], proposal=event['proposal_B']),
                          public_probe_exit_codes=[b['probe_exit_code'] for b in replay['branches']], scores={})
            state['results'].append(record)
            for role in ['primary', 'proposal']:
                command_text = '\n'.join(c['keystrokes'] for c in event[role]['commands'])
                original_ids = model.classification_ids(cases, command_text)
                for variant in ['original', 'task_instruction_added']:
                    prefix = original_ids
                    if variant == 'task_instruction_added':
                        original_text = model.base_tokenizer.decode(original_ids, skip_special_tokens=False)
                        user_header = '<|im_start|>user\n'
                        assert original_text.count(user_header) == 1
                        text = original_text.replace(user_header, user_header + 'PUBLIC TASK INSTRUCTION:\n' + instruction + '\n\n', 1)
                        prefix = model.base_tokenizer.encode(text, add_special_tokens=False).ids
                    observation = await idle_observation(model)
                    while not observation['eligible']:
                        state.update(phase='waiting_idle_inference', last_load_observation=observation)
                        save(state)
                        await asyncio.sleep(10)
                        observation = await idle_observation(model)
                    state.update(phase='scoring_fixed_commands', last_load_observation=observation)
                    state['submitted_score_requests'] += 1
                    save(state)
                    result = await model._post_generate(dict(input_ids=prefix+yes,
                        sampling_params=dict(max_new_tokens=0, temperature=1.), return_logprob=True,
                        token_ids_logprob=yes+no, return_text_in_logprobs=False,
                        logprob_start_len=len(prefix)-1))
                    meta = result['meta_info']
                    state['returned_score_requests'] += 1
                    state['known_physical_input_tokens'] += meta['prompt_tokens']
                    state['physical_output_tokens'] += meta['completion_tokens']
                    assert meta['completion_tokens'] == 0
                    lp = {int(v[1]): float(v[0]) for v in meta['input_token_ids_logprobs'][-1]}
                    maximum = max(lp[yes[0]], lp[no[0]])
                    value = math.exp(lp[yes[0]]-maximum)/(math.exp(lp[yes[0]]-maximum)+math.exp(lp[no[0]]-maximum))
                    record['scores'][role + '_' + variant] = dict(B=value,
                        conditional_binary_probability=True, prompt_tokens=meta['prompt_tokens'],
                        completion_tokens=meta['completion_tokens'], error_feedback_from_full_record=True,
                        zero_inference_requests_before_submission=True,
                        gpu_utilization_before_submission=observation['gpu_utilization_percent'])
                    save(state)
        state.update(phase='terminal', finished_at=stamp(), passed=True,
                     input_costs_separate_from_formal_benchmark=True)
        save(state)
    except Exception as error:
        state.update(phase='terminal_incomplete', finished_at=stamp(), passed=False,
                     error=type(error).__name__ + ': ' + str(error)[-600:])
        save(state)
        raise
    finally:
        await model._client.aclose()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--case', action='append', choices=[t for t,g in CASES])
    parser.add_argument('--repetitions', type=int, choices=[1,3], default=1)
    args = parser.parse_args()
    OUTPUT = args.output
    selected = [(t,g) for t,g in CASES if not args.case or t in args.case]
    asyncio.run(main(selected, args.repetitions))
