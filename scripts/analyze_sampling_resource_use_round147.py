"""Resource and reasoning coverage from fixed local trajectories; no model calls."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / 'artifacts'
CLOSE_THINK = 248069


def read(path):
    return json.loads(path.read_text())


def jsonlines(path):
    if path.exists():
        with path.open() as stream:
            for line in stream:
                yield json.loads(line)


def interval_union(intervals):
    total = 0.
    end = float('-inf')
    for start, stop in sorted(intervals):
        total += max(0., stop - max(start, end))
        end = max(end, stop)
    return total


def trial_record(path, arm, cohort):
    outcome = read(path)
    directory = path.parent
    samples = [e for e in jsonlines(directory / 'agent/cumulative_mcmc_events.jsonl')
               if e.get('event') == 'sample']
    phase_tokens = Counter()
    close_positions = {}
    for sample in samples:
        ids = sample['completion_token_ids']
        closed = ids.index(CLOSE_THINK) if CLOSE_THINK in ids else None
        close_positions[sample['sample_id']] = closed
        if closed is None:
            phase_tokens['tokens_without_close_marker'] += len(ids)
            phase_tokens['replies_without_close_marker'] += 1
        else:
            phase_tokens['thinking_tokens_before_close'] += closed
            phase_tokens['close_markers'] += 1
            phase_tokens['tokens_after_close'] += len(ids) - closed - 1
    physical = defaultdict(Counter)
    intervals = defaultdict(list)
    response_count = 0
    for response in jsonlines(directory / 'physical-rpc.jsonl'):
        response_count += 1
        usage = response['usage']
        rows = usage.get('rows') or [usage]
        requested = response.get('requested_output')
        if requested == 0:
            kind = 'critic_prefill' if 'rows' in usage else 'native_topk_prefill'
        elif requested == 1 and len(rows) == 1 and rows[0].get('prompt_tokens') == 64 and 'rows' in usage:
            kind = 'short_context_critic'
        else:
            kind = 'student_generation'
        counts = physical[kind]
        counts['HTTP_responses'] += 1
        counts['sequence_rows'] += len(rows)
        counts['known_input_tokens'] += usage.get('prompt_tokens', 0)
        counts['known_cached_tokens'] += usage.get('cached_tokens', 0)
        counts['known_output_tokens'] += usage.get('completion_tokens', 0)
        times = []
        for row in rows:
            end = row.get('response_sent_to_client_ts')
            latency = row.get('e2e_latency')
            if isinstance(end, (float, int)) and isinstance(latency, (float, int)):
                times.append((end - latency, end))
        if len(times) == len(rows):
            # Batched rows overlap in time. Never sum their individual latency.
            intervals[kind].append((min(a for a, _ in times), max(b for _, b in times)))
        else:
            counts['HTTP_responses_without_server_timing'] += 1
    for kind, counts in physical.items():
        counts['server_interval_seconds'] = interval_union(intervals[kind])
        counts['known_uncached_input_tokens'] = counts['known_input_tokens'] - counts['known_cached_tokens']
    steps_path = directory / 'agent/full_support_value_steps.jsonl'
    full_support = steps_path.exists()
    if not full_support:
        steps_path = directory / 'agent/online_value_steps.jsonl'
    decision_phases = defaultdict(Counter)
    for step in jsonlines(steps_path):
        generation = step['generation']
        if generation not in close_positions:
            phase = 'unpublished_reply'
        elif close_positions[generation] is None:
            phase = 'published_without_close_marker'
        elif step['offset'] <= close_positions[generation]:
            phase = 'thinking'
        else:
            phase = 'after_thinking_close'
        if full_support:
            changed = step['changed_native_proposal']
        else:
            cumulative = 0.
            native_index = len(step['base_probabilities_on_support']) - 1
            for i, probability in enumerate(step['base_probabilities_on_support']):
                cumulative += probability
                if step['uniform'] < cumulative:
                    native_index = i
                    break
            changed = native_index != step['selected_index']
        decision_phases[phase]['sites'] += 1
        decision_phases[phase]['changed_draws'] += changed
    published = sum(len(e['completion_token_ids']) for e in samples)
    native_output = physical['student_generation']['known_output_tokens']
    result_path = directory / 'result.json'
    execution = read(result_path).get('agent_execution') if result_path.exists() else None
    agent_seconds = None
    if execution and execution.get('started_at') and execution.get('finished_at'):
        agent_seconds = (datetime.fromisoformat(execution['finished_at'].replace('Z', '+00:00'))
                         - datetime.fromisoformat(execution['started_at'].replace('Z', '+00:00'))).total_seconds()
    return dict(task=outcome['task'], arm=arm, cohort=cohort, outcome=str(path), reward=outcome['raw_reward'],
                agent_execution_seconds=agent_seconds, published_replies=len(samples), published_tokens=published,
                published_phase_tokens=dict(phase_tokens), physical_phases=dict(physical),
                known_native_output_not_in_published_IDs=native_output - published,
                final_usage_unknown_requests=(outcome.get('physical_RPC') or {}).get('requests', response_count) - response_count,
                decision_phases=dict(decision_phases))


def aggregate(records):
    physical = defaultdict(Counter)
    phases = Counter()
    decisions = defaultdict(Counter)
    for r in records:
        phases.update(r['published_phase_tokens'])
        for name, counters in r['physical_phases'].items():
            physical[name].update(counters)
        for name, counters in r['decision_phases'].items():
            decisions[name].update(counters)
    published = sum(r['published_tokens'] for r in records)
    thinking = phases['thinking_tokens_before_close']
    after = phases['tokens_after_close']
    times = [r['agent_execution_seconds'] for r in records if r['agent_execution_seconds'] is not None]
    return dict(trials=len(records), successes=sum(r['reward'] == 1 for r in records),
                published_replies=sum(r['published_replies'] for r in records), published_tokens=published,
                published_phase_tokens=dict(phases),
                thinking_fraction_among_marker_classified_tokens=thinking / (thinking + after) if thinking + after else None,
                physical_phases=dict(physical), decision_phases=dict(decisions),
                known_native_output_not_in_published_IDs=sum(r['known_native_output_not_in_published_IDs'] for r in records),
                final_usage_unknown_requests=sum(r['final_usage_unknown_requests'] for r in records),
                median_agent_execution_seconds=statistics.median(times) if times else None)


def main():
    protocol = read(ART / 'dense_prefix_value_bias_round141_20261016/protocol.json')
    paths = sorted({c['source_outcome'] for c in protocol['cases']})
    records = [trial_record(Path(path), 'native_base', 'fixed_historical140') for path in paths]
    study = read(ART / 'prefix_value_study_round128_20261016.json')
    for row in study['records']:
        if row['official_valid'] and '127.0.0.1' in row['endpoint']:
            records.append(trial_record(Path(row['outcome']), row['arm'], 'current_local_main'))
    contrast = read(ART / 'tb21_analysis_qwen35_context_contrast_pilot_round146_20261016.json')
    for row in contrast['records']:
        if row['official_valid']:
            records.append(trial_record(Path(row['outcome']), row['arm'], 'context_contrast146'))
    groups = defaultdict(list)
    for row in records:
        groups[row['cohort'] + '/' + row['arm']].append(row)
    fixed = [r for r in records if r['cohort'] == 'fixed_historical140']
    for reward in [0., 1.]:
        groups['fixed_historical140/reward' + str(int(reward))] = [r for r in fixed if r['reward'] == reward]
    result = dict(at=datetime.now(timezone.utc).isoformat(), records=records,
                  summaries={name: aggregate(rows) for name, rows in groups.items()},
                  source_snapshots=dict(fixed140_protocol=protocol['registered_at'], main_study=study['at'],
                                        context_contrast=contrast['at']),
                  new_model_calls=0, sampling_policy_changed=False,
                  scope='Fixed140 historical native trajectories plus currently completed local trials. Outcome-stratified descriptive analysis only; no future policy fitted or selected here.',
                  limitations=[
                      'Teacher-forced input counts include cached tokens; uncached input counts and server elapsed time are reported separately. They are not GPU seconds or FLOPs.',
                      'Batch latency is the union of row time intervals, not the sum of parallel rows. Server intervals exclude client transport and unknown unfinished requests.',
                      'Thinking ends at exact tokenizer closing marker248069. Replies without that marker remain separately unclassified.',
                      'Native output absent from published reply IDs can include unpublished replies and stripped stop IDs; it is not all proven wasted thinking.',
                      'Completed-only current cohorts and historical cohorts have different task coverage and shared endpoint loads; their aggregate rates and speeds are not matched causal comparisons.',
                      'Resource cost is not a success-opportunity-loss bound. No task improvement follows from reducing calls or reasoning tokens.'
                  ])
    path = ART / 'sampling_resource_use_round147_20261016.json'
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, indent=2) + '\n')
    temporary.replace(path)
    print(json.dumps(dict(at=result['at'], summaries=result['summaries'], output=str(path)), indent=2))
    return result


if __name__ == '__main__':
    main()
