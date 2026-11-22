"""Idle-only frozen Qwen scorer on an independent task-held-out public split.

Labels forecast a later public rerun after a sequence; they are not causal
single-action rewards, hidden benchmark grades, or task-completion labels.
"""
import asyncio
from collections import Counter
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import sys

ROOT = Path('/cpfs01/pnx/power_agent')
SOURCE = ROOT / 'artifacts/tb21_full80k_source_qwen35_round90_20261014'
sys.path[:0] = [str(SOURCE), str(ROOT), '/cpfs01/pnx/terminal-bench-2-1']
os.environ['LITELLM_LOCAL_MODEL_COST_MAP'] = 'True'
import numpy as np
from power_agent.full_action_semantic_sampling_round84 import FullActionSemanticLLM
from power_agent.semantic_repair_sampling_round77 import VerifiedRecoveryMemory
from power_agent.diagnostic_experience_power import ReturnedTokenBudget
from research.sampling.power_sampling import _Usage
from scripts.probe_qwen35_task_context_scores_round97 import idle_observation

DATA = ROOT / 'artifacts/public_progress_training_data_round76_20261013.json'
OUTPUT = ROOT / 'artifacts/qwen35_public_rerun_scorer_evaluation_round99_20261014.json'
PROTOCOL = ROOT / 'artifacts/qwen35_public_rerun_scorer_protocol_round99_20261014.json'


def save(path, data):
    data['updated_at'] = datetime.now(timezone.utc).isoformat()
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def prepare():
    if PROTOCOL.exists():
        return json.loads(PROTOCOL.read_text())
    records = [r for r in json.loads(DATA.read_text())['records'] if r['rerun_verified'] is not None]
    groups = np.array([r['task'] for r in records])
    labels = np.array([r['rerun_verified'] for r in records])
    unique_groups = np.unique(groups)
    permutation = np.random.RandomState(20261075).permutation(len(unique_groups))
    test_groups = set(unique_groups[permutation[:int(np.ceil(.3*len(unique_groups)))]])
    test = np.array([i for i,g in enumerate(groups) if g in test_groups])
    train = np.array([i for i,g in enumerate(groups) if g not in test_groups])
    assert not set(groups[train]).intersection(groups[test])
    memory = VerifiedRecoveryMemory(SOURCE / 'repair_memory.json')
    held_out = set(groups[test])
    original_cases = len(memory.cases)
    memory.cases = [c for c in memory.cases if c['task_name'] not in held_out]
    assert not {c['task_name'] for c in memory.cases}.intersection(held_out)
    protocol = dict(data=str(DATA), frozen_source=str(SOURCE), split_seed=20261075,
        train_records=len(train), held_out_records=len(test), held_out_tasks=len(held_out),
        held_out_labels=dict(Counter(str(labels[i]) for i in test)),
        held_out_record_indices=[int(i) for i in test], original_memory_cases=original_cases,
        diagnostic_memory_cases=len(memory.cases), reference_tasks_disjoint_from_evaluation=True,
        frozen_memory_file_modified=False, full_action_scored=True, fixed_short_action_prefix=False,
        task_actors_created=0, task_VMs_created=0, max_concurrent_diagnostic_requests=1,
        scheduling='Submit only with zero running/waiting inference requests and all GPUs <=45% utilization.',
        label_scope='Observed later public rerun of the earlier failing command; intermediate actions and state can contribute. Not causal current-action value.',
        benchmark_grades_used=False, deployed_method_modified=False,
        hypothesis='Does the frozen full-command compatibility score forecast independently recorded public recovery on task-held-out groups?')
    save(PROTOCOL, protocol)
    return protocol


async def main():
    if OUTPUT.exists():
        raise RuntimeError('Preserve an existing submitted scorer evaluation and costs')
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
    protocol = prepare()
    records = [r for r in json.loads(DATA.read_text())['records'] if r['rerun_verified'] is not None]
    tasks = {r['task_name']: r['instruction'] for r in json.loads((ROOT / 'data/terminal_training_trajectories_20261005/reference_index.json').read_text())['records']}
    held_out = {records[i]['task'] for i in protocol['held_out_record_indices']}
    memory = VerifiedRecoveryMemory(SOURCE / 'repair_memory.json')
    memory.cases = [c for c in memory.cases if c['task_name'] not in held_out]
    model = FullActionSemanticLLM(model_name='Qwen/Qwen3.5-35B-A3B',
        api_base='http://127.0.0.1:18610/v1', tokenizer_path='/cpfs01/models/Qwen/Qwen3.5-35B-A3B',
        alpha=1., proposal_temperature=1., mcmc_steps=0, block_count=1,
        max_tokens=80000, max_input_tokens=262144, request_timeout_sec=30.,
        direct_action_mode=False, action_prefill_mode=False, local_prefix_tokens=0, full_action_mh=False)
    model.configure_experience('', 1., 1.)
    model.returned_budget = ReturnedTokenBudget(1_000_000_000)
    usage = _Usage()
    state = dict(pid=os.getpid(), phase='waiting_idle_inference', protocol=str(PROTOCOL),
        expected_records=protocol['held_out_records'], submitted_score_requests=0,
        returned_score_requests=0, known_physical_input_tokens=0, physical_output_tokens=0,
        full_actions_not_short_prefixes=True, result_records=[], unavailable_case_records=[],
        frozen_reference_memory_file_modified=False, no_benchmark_gain_claim=True)
    save(OUTPUT, state)
    try:
        for index in protocol['held_out_record_indices']:
            record = records[index]
            cases = memory.retrieve(tasks[record['task']], record['before'])
            if not cases:
                state['unavailable_case_records'].append(index)
                save(OUTPUT, state)
                continue
            observation = await idle_observation(model)
            while not observation['eligible']:
                state.update(phase='waiting_idle_inference', last_load_observation=observation)
                save(OUTPUT, state)
                await asyncio.sleep(10)
                observation = await idle_observation(model)
            state.update(phase='scoring_independent_public_action', last_load_observation=observation)
            state['submitted_score_requests'] += 1
            save(OUTPUT, state)
            model.repair_feedback = record['before']
            tokens = model.base_tokenizer.encode(record['full_action'], add_special_tokens=False).ids
            B = await model._candidate_potential(cases, tokens, usage)
            meta = model.semantic_score_records[-1]
            assert meta['completion_tokens'] == 0
            state['returned_score_requests'] += 1
            state['known_physical_input_tokens'] += meta['prompt_tokens']
            state['physical_output_tokens'] += meta['completion_tokens']
            state['result_records'].append(dict(record_index=index, task=record['task'],
                rerun_label=record['rerun_verified'], B=B, prompt_tokens=meta['prompt_tokens'],
                label_probability_mass=meta['label_probability_mass'],
                action_native_tokens=len(tokens), reference_case_names=meta['cases'],
                zero_running_and_waiting_before_submission=True,
                gpu_utilization_before_submission=observation['gpu_utilization_percent']))
            save(OUTPUT, state)
        labels = np.array([r['rerun_label'] for r in state['result_records']])
        scores = np.array([r['B'] for r in state['result_records']])
        positives, negatives = scores[labels == 1], scores[labels == 0]
        AUC = np.mean((positives[:,None] > negatives[None,:]) + .5*(positives[:,None] == negatives[None,:]))
        state.update(phase='terminal', finished_at=datetime.now(timezone.utc).isoformat(),
            scored_records=len(scores), AUC=float(AUC),
            balanced_accuracy_at_0_5=float((np.mean(positives >= .5)+np.mean(negatives < .5))/2),
            constant_positive_accuracy=float(labels.mean()),
            mean_B_for_positive=float(scores[labels == 1].mean()),
            mean_B_for_negative=float(scores[labels == 0].mean()),
            interpretation='Public rerun forecast only; labels do not identify counterfactual Q, benchmark gain or action causality.')
        save(OUTPUT, state)
    except Exception as error:
        state.update(phase='terminal_incomplete', error=type(error).__name__ + ': ' + str(error)[-600:])
        save(OUTPUT, state)
        raise
    finally:
        await model._client.aclose()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true')
    args = parser.parse_args()
    if args.prepare:
        print(json.dumps(prepare()))
    else:
        asyncio.run(main())
