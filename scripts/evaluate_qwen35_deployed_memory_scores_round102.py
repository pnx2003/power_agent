"""Idle-only follow-up aligning the diagnostic with deployed retrieval examples.

Reuses scores only where the exact formatted example text is unchanged.
This is a posthoc context-alignment check, not another independent holdout.
"""
import argparse
import asyncio
from collections import Counter
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path

from scripts.evaluate_qwen35_public_rerun_scores_round99 import (
    ROOT, SOURCE, FullActionSemanticLLM, VerifiedRecoveryMemory, ReturnedTokenBudget,
    _Usage, idle_observation, save, np,
)

ORIGINAL = ROOT / 'artifacts/qwen35_public_rerun_scorer_evaluation_round99_20261014.json'
RETRIEVAL = ROOT / 'artifacts/qwen35_public_rerun_retrieval_comparison_round101_20261014.json'
PROTOCOL = ROOT / 'artifacts/qwen35_deployed_memory_score_protocol_round102_20261014.json'
OUTPUT = ROOT / 'artifacts/qwen35_deployed_memory_score_evaluation_round102_20261014.json'


def prepare():
    if PROTOCOL.exists():
        return json.loads(PROTOCOL.read_text())
    original = json.loads(ORIGINAL.read_text())
    assert original['phase'] == 'terminal'
    comparison = json.loads(RETRIEVAL.read_text())
    rows = comparison['records']
    protocol = dict(
        registered_at=datetime.now(timezone.utc).isoformat(),
        original_evaluation=str(ORIGINAL), retrieval_comparison=str(RETRIEVAL),
        frozen_source=str(SOURCE), memory_cases=comparison['summary']['full_memory_cases'],
        original_registered_records=len(rows), scoring_available_records=original['scored_records'],
        fixed_score_record_indices=[r['record_index'] for r in rows if r['already_scored']],
        reused_identical_example_indices=[r['record_index'] for r in rows
            if r['already_scored'] and r['formatted_example_text_identical']],
        new_score_record_indices=[r['record_index'] for r in rows
            if r['already_scored'] and not r['formatted_example_text_identical']],
        skipped_no_experience_indices=original['unavailable_case_records'],
        label_counts=dict(Counter(str(r['rerun_label']) for r in original['result_records'])),
        posthoc_after_strict_holdout_result=True,
        independence_scope='The full memory can contain examples from other held-out tasks; current-task instructions are excluded by the frozen deployed retriever. Context alignment only.',
        label_scope='Later public rerun after intervening actions; not causal action value or benchmark completion.',
        scheduling='One zero-output score request only after zero running/waiting requests and every GPU <=45%.',
        full_action_scored=True, task_actors_created=0, task_VMs_created=0,
        deployed_method_modified=False, original_results_overwritten=False,
    )
    save(PROTOCOL, protocol)
    return protocol


async def main():
    if OUTPUT.exists():
        raise RuntimeError('Preserve the existing follow-up and its costs')
    from dotenv import load_dotenv
    from loguru import logger
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for key in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'all_proxy', 'ALL_PROXY'):
        os.environ.pop(key, None)
    logger.remove()
    logger.disable('agentbay')
    logging.basicConfig(level=logging.ERROR)
    protocol = prepare()
    original = json.loads(ORIGINAL.read_text())
    old_protocol = json.loads(Path(original['protocol']).read_text())
    data = [r for r in json.loads(Path(old_protocol['data']).read_text())['records']
            if r['rerun_verified'] is not None]
    instructions = {r['task_name']: r['instruction'] for r in json.loads(
        (ROOT / 'data/terminal_training_trajectories_20261005/reference_index.json').read_text())['records']}
    comparison = {r['record_index']: r for r in json.loads(RETRIEVAL.read_text())['records']}
    previous = {r['record_index']: r for r in original['result_records']}
    memory = VerifiedRecoveryMemory(SOURCE / 'repair_memory.json')
    model = FullActionSemanticLLM(model_name='Qwen/Qwen3.5-35B-A3B',
        api_base='http://127.0.0.1:18610/v1', tokenizer_path='/cpfs01/models/Qwen/Qwen3.5-35B-A3B',
        alpha=1., proposal_temperature=1., mcmc_steps=0, block_count=1,
        max_tokens=80000, max_input_tokens=262144, request_timeout_sec=30.,
        direct_action_mode=False, action_prefill_mode=False, local_prefix_tokens=0, full_action_mh=False)
    model.configure_experience('', 1., 1.)
    model.returned_budget = ReturnedTokenBudget(1_000_000_000)
    usage = _Usage()
    state = dict(pid=os.getpid(), phase='waiting_idle_inference', protocol=str(PROTOCOL),
        expected_new_score_requests=len(protocol['new_score_record_indices']),
        submitted_score_requests=0, returned_score_requests=0,
        known_physical_input_tokens=0, physical_output_tokens=0,
        reused_score_records=len(protocol['reused_identical_example_indices']),
        result_records=[], deployed_method_modified=False, benchmark_gain_claim=False)
    save(OUTPUT, state)
    try:
        new_indices = set(protocol['new_score_record_indices'])
        for index in protocol['fixed_score_record_indices']:
            record = data[index]
            cases = memory.retrieve(instructions[record['task']], record['before'])
            assert [c['task_name'] for c in cases] == comparison[index]['full_memory_case_names']
            if index not in new_indices:
                assert comparison[index]['formatted_example_text_identical']
                state['result_records'].append(dict(previous[index],
                    score_source='reused_identical_formatted_examples', original_evaluation=str(ORIGINAL)))
                save(OUTPUT, state)
                continue
            observation = await idle_observation(model)
            while not observation['eligible']:
                state.update(phase='waiting_idle_inference', last_load_observation=observation)
                save(OUTPUT, state)
                await asyncio.sleep(10)
                observation = await idle_observation(model)
            state.update(phase='scoring_deployed_examples', last_load_observation=observation)
            state['submitted_score_requests'] += 1
            save(OUTPUT, state)
            model.repair_feedback = record['before']
            tokens = model.base_tokenizer.encode(record['full_action'], add_special_tokens=False).ids
            B = await model._candidate_potential(cases, tokens, usage)
            meta = model.semantic_score_records[-1]
            assert meta['completion_tokens'] == 0
            state['returned_score_requests'] += 1
            state['known_physical_input_tokens'] += meta['prompt_tokens']
            state['result_records'].append(dict(record_index=index, task=record['task'],
                rerun_label=record['rerun_verified'], B=B, prompt_tokens=meta['prompt_tokens'],
                reference_case_names=meta['cases'], action_native_tokens=len(tokens),
                score_source='new_deployed_example_score', original_B=previous[index]['B'],
                zero_running_and_waiting_before_submission=True,
                gpu_utilization_before_submission=observation['gpu_utilization_percent']))
            save(OUTPUT, state)
        labels = np.array([r['rerun_label'] for r in state['result_records']])
        scores = np.array([r['B'] for r in state['result_records']])
        positive, negative = scores[labels == 1], scores[labels == 0]
        state.update(phase='terminal', finished_at=datetime.now(timezone.utc).isoformat(),
            scored_records=len(scores), AUC=float(np.mean((positive[:, None] > negative[None, :])
                + .5 * (positive[:, None] == negative[None, :]))),
            balanced_accuracy_at_0_5=float((np.mean(positive >= .5) + np.mean(negative < .5)) / 2),
            mean_B_for_positive=float(positive.mean()), mean_B_for_negative=float(negative.mean()),
            interpretation=protocol['independence_scope'])
        save(OUTPUT, state)
    except Exception as error:
        state.update(phase='terminal_incomplete', error=type(error).__name__ + ': ' + str(error)[-600:])
        save(OUTPUT, state)
        raise
    finally:
        await model._client.aclose()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true')
    args = parser.parse_args()
    if args.prepare:
        print(json.dumps(prepare()))
    else:
        asyncio.run(main())
