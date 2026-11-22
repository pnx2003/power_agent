"""Reconcile a prospective single-path policy with public feedback and raw RPCs."""
from datetime import datetime, timezone
import json
import math
from pathlib import Path

from power_agent.code_recipe_sampling_round157 import retained_mass
from power_agent.screen_feedback_signal_round167 import ScreenFeedbackSignal


def instrument_driver(source):
    marker = "                req.extensions['tb153_scalar']=isinstance(body.get('input_ids',[None])[0],int)"
    assert source.count(marker) == 1
    assert 'screen_recipe_requests_round206.jsonl' not in source
    return source.replace(marker, marker + """
                with (directory / 'screen_recipe_requests_round206.jsonl').open('a') as stream:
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
    requests = list(lines(directory/'screen_recipe_requests_round206.jsonl'))
    wire = list(lines(directory/'physical-rpc.jsonl'))
    events = list(lines(directory/'agent/cumulative_mcmc_events.jsonl'))
    samples = [e for e in events if e.get('event') == 'sample']
    modes = [e for e in events if e.get('event') == 'screen_feedback_mode']
    steps = list(lines(directory/'agent/code_recipe_steps_round157.jsonl'))
    errors, expected_modes = [], []
    if arm == 'screen_feedback_recipe':
        signal = ScreenFeedbackSignal()
        by_sample = {s['sample_id']: s for s in samples}
        for mode in modes:
            sample = by_sample.get(mode['sample_id'])
            if sample is None:
                errors.append(dict(kind='feedback_without_public_sample', sample=mode['sample_id']))
                continue
            params, recovery, delta = signal.update(sample['observation'])
            if (mode['parameters'] != params or mode['recovery'] != recovery
                    or mode['public_delta'] != delta):
                errors.append(dict(kind='public_signal_replay', sample=sample['sample_id']))
            expected_modes.append((datetime.fromisoformat(mode['timestamp']), params))
    fixed = dict(native_stats=(1., 0.), code_recipe=(.6, 0.), general_recipe=(1., 1.5),
                 screen_feedback_recipe=(.6, 0.))
    request_by_serial = {r['serial']: r for r in requests}
    for request in requests:
        temperature, presence = fixed[arm]
        for at, mode in expected_modes:
            if at <= datetime.fromisoformat(request['at']):
                temperature, presence = mode['temperature'], mode['presence_penalty']
        params = request['payload']['sampling_params']
        filtered = arm != 'native_stats'
        expected = dict(temperature=temperature, presence_penalty=presence,
            top_p=.95 if filtered else 1., top_k=20 if filtered else -1,
            min_p=0., repetition_penalty=1., sampling_seed=None)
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
        for sampled, top in zip(raw, tops):
            mass, count = retained_mass(top) if arm != 'native_stats' else (1., len(top))
            if arm != 'native_stats' and sampled[1] not in {entry[1] for entry in top[:count]}:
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
    if arm == 'screen_feedback_recipe' and len(modes) != len(samples):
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
        returned_modes=dict((str(t), sum(r['sampling_params']['temperature'] == t for r in wire)) for t in [.6, 1.]),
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
