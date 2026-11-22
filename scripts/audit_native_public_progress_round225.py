"""Reconcile a prospective single-path policy with public feedback and raw RPCs."""
from datetime import datetime, timezone
from collections import Counter
import json
import math
from pathlib import Path

from power_agent.code_recipe_sampling_round157 import retained_mass
from power_agent.screen_feedback_signal_round167 import ScreenFeedbackSignal


def instrument_driver(source):
    previous = 'native_screen_recipe_requests_round215.jsonl'
    if previous in source:
        assert source.count(previous) == 1
        return source.replace(previous, 'native_public_progress_requests_round225.jsonl')
    previous = 'screen_recipe_requests_round206.jsonl'
    if previous in source:
        assert source.count(previous) == 1
        return source.replace(previous, 'native_public_progress_requests_round225.jsonl')
    marker = "                req.extensions['tb153_scalar']=isinstance(body.get('input_ids',[None])[0],int)"
    assert source.count(marker) == 1
    assert 'native_public_progress_requests_round225.jsonl' not in source
    return source.replace(marker, marker + """
                with (directory / 'native_public_progress_requests_round225.jsonl').open('a') as stream:
                    stream.write(json.dumps(dict(serial=stats['requests'],at=stamp(),payload=body))+'\\n')""")


def lines(path):
    if path.exists():
        with path.open() as stream:
            for line in stream:
                yield json.loads(line)


def unconsumed_deadline_observation(samples, modes, events, requests, stop, known_charge):
    """A preserved action at the final deadline has no next generation policy."""
    if not samples or len(modes) != len(samples)-1:
        return None
    last = samples[-1]
    if ([m['sample_id'] for m in modes] != [s['sample_id'] for s in samples[:-1]]
            or not last.get('action_interrupted') or not known_charge
            or stop not in ['TimeoutError', 'SamplingBudgetExhausted']):
        return None
    interrupted = [e for e in events if e.get('event') == 'sampling_interrupted'
                   and e.get('reason') == stop]
    preserved = [e for e in events if e.get('event') == 'execution_interrupted_kept_live'
                 and e.get('sample_id') == last['sample_id']]
    if not interrupted or not preserved or not requests:
        return None
    at = datetime.fromisoformat(last['timestamp'])
    boundary = datetime.fromisoformat(interrupted[-1]['timestamp'])
    kept = datetime.fromisoformat(preserved[-1]['timestamp'])
    if not (boundary <= kept <= at) or any(
            datetime.fromisoformat(r['at']) >= boundary for r in requests):
        return None
    return dict(sample_id=last['sample_id'], reason=stop,
                subsequent_requests=0, transition_applied=False)


def audit_trial(directory, arm):
    directory = Path(directory)
    outcome = json.loads((directory/'outcome.json').read_text())
    requests = list(lines(directory/'native_public_progress_requests_round225.jsonl'))
    wire = list(lines(directory/'physical-rpc.jsonl'))
    events = list(lines(directory/'agent/cumulative_mcmc_events.jsonl'))
    samples = [e for e in events if e.get('event') == 'sample']
    event_name = ('native_public_progress_mode' if arm=='native_public_progress' else
                  'native_screen_feedback_mode' if arm=='native_screen_feedback_recipe' else 'screen_feedback_mode')
    modes = [e for e in events if e.get('event') == event_name]
    steps = list(lines(directory/'agent/code_recipe_steps_round157.jsonl'))
    errors, expected_modes = [], []
    if arm in ['native_public_progress','native_screen_feedback_recipe','screen_feedback_recipe']:
        signal = ScreenFeedbackSignal()
        action_counts = Counter()
        by_sample = {s['sample_id']: s for s in samples}
        for mode in modes:
            sample = by_sample.get(mode['sample_id'])
            if sample is None:
                errors.append(dict(kind='feedback_without_public_sample', sample=mode['sample_id']))
                continue
            _, recovery, delta = signal.update(sample['observation'])
            if arm == 'native_public_progress':
                public_error = recovery
                text = sample['response']
                try:
                    parsed = json.JSONDecoder().raw_decode(text[text.find('{'):])[0]
                except ValueError:
                    parsed = {}
                commands = tuple(c['keystrokes'] for c in parsed.get('commands', [])
                                 if c['keystrokes'].strip())
                occurrences = 0
                if commands and not any(sample.get(k) for k in [
                        'timeout_occurred', 'terminal', 'pending_completion_after', 'action_interrupted']):
                    key = (commands, sample['terminal_output'])
                    action_counts[key] += 1
                    occurrences = action_counts[key]
                repeated = occurrences >= 2
                if (mode['public_error'] != public_error or mode['repeated_action'] != repeated
                        or mode['identical_action_output_occurrences'] != occurrences):
                    errors.append(dict(kind='public_repetition_replay', sample=sample['sample_id']))
                recovery = public_error or repeated
            native = arm in ['native_screen_feedback_recipe', 'native_public_progress']
            params = dict(temperature=1. if native or recovery else .6, presence_penalty=1.5 if recovery else 0.,
                          top_p=.95 if recovery or not native else 1., top_k=20 if recovery or not native else -1)
            recorded = params if native else {k:params[k]for k in ['temperature','presence_penalty']}
            if (mode['parameters'] != recorded or mode['recovery'] != recovery
                    or mode['public_delta'] != delta):
                errors.append(dict(kind='public_signal_replay', sample=sample['sample_id']))
            expected_modes.append((datetime.fromisoformat(mode['timestamp']), params))
    fixed = dict(native_stats=dict(temperature=1.,presence_penalty=0.,top_p=1.,top_k=-1),
        code_recipe=dict(temperature=.6,presence_penalty=0.,top_p=.95,top_k=20),
        general_recipe=dict(temperature=1.,presence_penalty=1.5,top_p=.95,top_k=20),
        native_screen_feedback_recipe=dict(temperature=1.,presence_penalty=0.,top_p=1.,top_k=-1),
        native_public_progress=dict(temperature=1.,presence_penalty=0.,top_p=1.,top_k=-1),
        screen_feedback_recipe=dict(temperature=.6,presence_penalty=0.,top_p=.95,top_k=20))
    request_by_serial = {r['serial']: r for r in requests}
    for request in requests:
        profile = dict(fixed[arm])
        for at, mode in expected_modes:
            if at <= datetime.fromisoformat(request['at']):
                profile = mode
        params = request['payload']['sampling_params']
        expected = dict(profile, min_p=0., repetition_penalty=1., sampling_seed=None)
        if any(params.get(k) != value for k, value in expected.items()):
            errors.append(dict(kind='request_public_policy', serial=request['serial'], expected=expected))
        body = request['payload']
        if (not 0 < params['max_new_tokens'] <= 80000 or body.get('top_logprobs_num') != 64
                or body.get('require_reasoning') is not True
                or not isinstance(body['input_ids'][0], int)
                or params['stop_token_ids'] != [248044, 248046]):
            errors.append(dict(kind='request_transport_or_cap', serial=request['serial']))
    all_ids, all_q, all_norms = [], [], []
    for response in wire:
        request = request_by_serial.get(response['serial'])
        if request is None or response['sampling_params'] != request['payload']['sampling_params']:
            errors.append(dict(kind='response_request_pair', serial=response['serial']))
        raw = response['usage'].get('output_token_logprobs', [])
        tops = response['usage'].get('output_top_logprobs', [])
        if len(raw) != len(tops):
            errors.append(dict(kind='response_telemetry', serial=response['serial']))
        ids, q, norms = [], [], []
        filtered = response['sampling_params']['top_k'] == 20
        for sampled, top in zip(raw, tops):
            mass, count = retained_mass(top) if filtered else (1., len(top))
            if filtered and sampled[1] not in {entry[1] for entry in top[:count]}:
                errors.append(dict(kind='sample_outside_support', serial=response['serial']))
            ids.append(sampled[1])
            norms.append(math.log(mass))
            q.append(sampled[0]-math.log(mass))
        all_ids.append(ids)
        all_q.append(q)
        all_norms.append(norms)
    used, cursor = set(), 0
    for sample in samples:
        match = next((i for i in range(cursor, len(wire))
                      if all_ids[i] == sample['completion_token_ids']), None)
        if match is None:
            errors.append(dict(kind='published_sample_without_rpc', sample=sample['sample_id']))
            continue
        used.add(match)
        cursor = match+1
        for key in ['base_logprobs', 'proposal_logprobs']:
            if len(sample[key]) != len(all_q[match]) or any(
                    not math.isclose(a, b, abs_tol=1e-10) for a, b in zip(sample[key], all_q[match])):
                errors.append(dict(kind='published_density', sample=sample['sample_id'], key=key))
    if len(steps) != len(wire):
        errors.append(dict(kind='returned_density_records', records=len(steps), responses=len(wire)))
    for step, norms in zip(steps, all_norms):
        actual = step['log_normalizers']
        if len(actual) != len(norms) or any(not math.isclose(a, b, abs_tol=1e-10)
                                           for a, b in zip(actual, norms)):
            errors.append(dict(kind='generation_density_record', generation=step['generation']))
    rpc = outcome['physical_RPC']
    known_tokens = sum(r['usage'].get('completion_tokens', 0) for r in wire)
    known_charge = outcome['output_charge'] == known_tokens
    if not known_charge or len(requests) != rpc['requests'] or len(wire) != rpc['responses']:
        errors.append(dict(kind='physical_usage_reconciliation'))
    stop = outcome.get('actor_metadata', {}).get('metadata', {}).get('cumulative_mcmc_power', {}).get('sampler_stop_reason')
    deadline = stop in ['TimeoutError', 'SamplingBudgetExhausted'] and any(
        e.get('event') == 'sampling_interrupted' and e.get('reason') == stop for e in events)
    unconsumed = None
    if arm in ['native_public_progress','native_screen_feedback_recipe','screen_feedback_recipe'] and len(modes) != len(samples):
        unconsumed = unconsumed_deadline_observation(samples, modes, events, requests, stop, known_charge)
        if unconsumed is None:
            errors.append(dict(kind='feedback_transition_count', samples=len(samples), modes=len(modes)))
    unpublished = [i for i in range(len(wire)) if i not in used]
    if unpublished and not (unpublished == [len(wire)-1] and deadline and known_charge):
        errors.append(dict(kind='unexplained_unpublished_rpc', indices=unpublished))
    returned = {r['serial'] for r in wire}
    return dict(arm=arm, all_checked_consistent=not errors if requests and samples else None,
        physical_requests=len(requests), physical_responses=len(wire), samples_checked=len(used),
        public_transitions_checked=len(expected_modes),
        final_unconsumed_deadline_observation=unconsumed,
        returned_modes=dict(raw_native=sum(r['sampling_params']['top_k']==-1 for r in wire),
                            filtered=sum(r['sampling_params']['top_k']==20 for r in wire)),
        known_returned_tokens_charged=known_charge,
        known_unpublished_tokens=sum(len(all_ids[i]) for i in unpublished),
        unknown_usage_request_serials=[r['serial'] for r in requests if r['serial'] not in returned],
        errors=errors, scope='Public signal, serialized request, same-forward density and returned-token reconciliation only. No efficacy claim or filled unknown usage.')


def main(manifest_path, analysis, output_path):
    manifest = json.loads(Path(manifest_path).read_text())
    records = []
    for row in manifest['rows']:
        path = Path(row['outcome'])
        if not path.exists() or json.loads(path.read_text()).get('phase') != 'terminal':
            continue
        records.append(dict(task=row['task'], **audit_trial(path.parent, row['arm'])))
    result = dict(at=datetime.now(timezone.utc).isoformat(), terminal_checked=len(records),
        all_checked_consistent=all(r['all_checked_consistent'] is True for r in records) if records else None,
        records=records, complete=analysis['complete'], costs=analysis['costs'],
        unknown_final_usage_requests=analysis['unknown_final_usage_requests'],
        task_gain_proven=False, scope='Completed original attempts only; independent public-signal/request/density audit, not a gain claim.')
    path = Path(output_path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, indent=2)+'\n')
    temporary.replace(path)
    return result
