"""Read first actual environments/replies and live public-signal scheduling."""
from datetime import datetime, timezone
from collections import Counter
import json
import math
from pathlib import Path
import tomllib

from power_agent.code_recipe_sampling_round157 import retained_mass
from power_agent.screen_feedback_signal_round167 import ScreenFeedbackSignal

ART = Path('/cpfs01/pnx/power_agent/artifacts')
TAG = 'qwen35_native_public_progress_screen_round226_20261017'


def lines(path, limit=None):
    if not path.exists():
        return []
    result = []
    with path.open() as stream:
        for line in stream:
            if line.endswith('\n'):
                result.append(json.loads(line))
            if limit is not None and len(result) >= limit:
                break
    return result


def main(both_endpoints=False):
    manifest = json.loads((ART/('tb21_manifest_'+TAG+'.json')).read_text())
    checks = []
    selected = manifest['rows'][:8] if both_endpoints else [
        r for r in manifest['rows'] if '109.22.128.148' in r['endpoint']][:4]
    for row in selected:
        directory = Path(row['outcome']).parent
        cfg = json.loads(Path(row['configuration']).read_text())
        task = tomllib.loads((Path(cfg['task']['path'])/'task.toml').read_text())
        expected = [task['environment']['memory_mb']*1024**2, int(task['environment']['cpus']*1e9)]
        resources = lines(directory/'resource-readback.jsonl')
        resource_ok = len({r['container'] for r in resources}) >= 3 and all(
            r['passed'] and r['actual'] == expected and r['expected'] == expected for r in resources)
        requests = lines(directory/'native_public_progress_requests_round225.jsonl')
        wire = lines(directory/'physical-rpc.jsonl', 1)
        events = lines(directory/'agent/cumulative_mcmc_events.jsonl')
        samples = [e for e in events if e.get('event') == 'sample']
        check = dict(task=row['task'], arm=row['arm'], endpoint=row['endpoint'],
                     resources_match_original=resource_ok, first_reply_ready=False)
        if requests and wire and samples:
            body, response, sample = requests[0]['payload'], wire[0], samples[0]
            params = body['sampling_params']
            temperature = 1. if row['arm'] in ['native_stats','native_screen_feedback_recipe','native_public_progress'] else .6
            presence = 0.
            filtered = row['arm'] not in ['native_stats','native_screen_feedback_recipe','native_public_progress']
            required = dict(temperature=temperature, presence_penalty=presence, top_p=.95 if filtered else 1.,
                top_k=20 if filtered else -1, max_new_tokens=80000, sampling_seed=None)
            policy_ok = all(params[k] == value for k, value in required.items())
            raw, tops = response['usage']['output_token_logprobs'], response['usage']['output_top_logprobs']
            ids = [x[1] for x in raw]
            q = [lp[0]-math.log(retained_mass(top)[0] if filtered else 1.) for lp, top in zip(raw,tops)]
            density_ok = len(raw) == len(tops) and sample['completion_token_ids'] == ids and all(
                len(sample[key]) == len(q) and all(math.isclose(a,b,abs_tol=1e-10)
                    for a,b in zip(sample[key],q)) for key in ['base_logprobs','proposal_logprobs'])
            check.update(first_reply_ready=policy_ok and density_ok,
                actual_first_parameters=params, first_reply_tokens=len(ids), first_published_density_consistent=density_ok)
        if row['arm'] in ['native_public_progress','native_screen_feedback_recipe'] and events:
            by_sample = {s['sample_id']: s for s in samples}
            signal, expected_modes = ScreenFeedbackSignal(), []
            schedule_ok = True
            native = True
            progress = row['arm']=='native_public_progress'
            counts = Counter()
            event_name = 'native_public_progress_mode' if progress else 'native_screen_feedback_mode'
            for e in [e for e in events if e.get('event') == event_name]:
                sample = by_sample[e['sample_id']]
                _, recovery, delta = signal.update(sample['observation'])
                if progress:
                    public_error = recovery
                    text = sample['response']
                    try:
                        parsed = json.JSONDecoder().raw_decode(text[text.find('{'):])[0]
                    except ValueError:
                        parsed = {}
                    commands = tuple(c['keystrokes'] for c in parsed.get('commands', []) if c['keystrokes'].strip())
                    occurrences = 0
                    if commands and not any(sample.get(k) for k in [
                            'timeout_occurred','terminal','pending_completion_after','action_interrupted']):
                        key = (commands, sample['terminal_output'])
                        counts[key] += 1
                        occurrences = counts[key]
                    repeated = occurrences >= 2
                    schedule_ok &= (e['public_error']==public_error and e['repeated_action']==repeated
                                    and e['identical_action_output_occurrences']==occurrences)
                    recovery = public_error or repeated
                params = dict(temperature=1. if native or recovery else .6,presence_penalty=1.5 if recovery else 0.,
                              top_p=.95 if recovery or not native else 1.,top_k=20 if recovery or not native else -1)
                recorded = params if native else {k:params[k]for k in ['temperature','presence_penalty']}
                schedule_ok &= recorded == e['parameters'] and recovery == e['recovery'] and delta == e['public_delta']
                expected_modes.append((datetime.fromisoformat(e['timestamp']), params, bool(e.get('repeated_action'))))
            recoveries = 0
            repeat_recoveries = 0
            for r in requests:
                params = dict(temperature=1. if native else .6,presence_penalty=0.,top_p=1. if native else .95,top_k=-1 if native else 20)
                selected_repeat = False
                for at, mode, repeated in expected_modes:
                    if at <= datetime.fromisoformat(r['at']):
                        params = mode
                        selected_repeat = repeated
                actual = r['payload']['sampling_params']
                schedule_ok &= all(actual[k] == value for k,value in params.items())
                actual_recovery = actual['temperature'] == 1. and actual['presence_penalty'] == 1.5
                recoveries += actual_recovery
                repeat_recoveries += actual_recovery and selected_repeat
            check.update(live_public_transitions_checked=len(expected_modes), actual_request_modes_checked=len(requests),
                         live_schedule_consistent=bool(schedule_ok), actual_recovery_requests=recoveries,
                         actual_repeat_triggered_requests=repeat_recoveries)
        checks.append(check)
    ready = all(c['resources_match_original'] and c['first_reply_ready']
                and c.get('live_schedule_consistent',True) for c in checks)
    result = dict(at=datetime.now(timezone.utc).isoformat(), ready=ready, checks=checks,
        scope=('First8 actual environments across both endpoints' if both_endpoints else 'First4 remote actual environments')+
        '/complete first replies and live public-signal schedule only. Final whole-trial charge and official task outcomes remain separate. No efficacy claim.')
    if ready:
        name = ('native_public_progress_first_both_wire_readback_round228_20261017.json' if both_endpoints
                else 'native_public_progress_first_remote_wire_readback_round228_20261017.json')
        (ART/name).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
