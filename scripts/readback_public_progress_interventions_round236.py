"""Describe returned requests where repetition changes the frozen210 policy."""
from datetime import datetime, timezone
import json
from pathlib import Path


ART = Path('/cpfs01/pnx/power_agent/artifacts')
TAG = 'qwen35_native_public_progress_screen_round226_20261017'


def rows(path):
    if path.exists():
        with path.open() as stream:
            for line in stream:
                if line.endswith('\n'):
                    yield json.loads(line)


def main():
    manifest = json.loads((ART / f'tb21_manifest_{TAG}.json').read_text())
    audit = json.loads((ART / f'sampling_mechanism_audit_{TAG}.json').read_text())
    checked = {(r['task'],r['arm']):r['all_checked_consistent']
               for r in audit['static_records']}
    records = []
    for row in manifest['rows']:
        if row['arm'] != 'native_public_progress':
            continue
        directory = Path(row['outcome']).parent
        request_path = directory/'native_public_progress_requests_round225.jsonl'
        if not request_path.exists():
            continue
        requests = [dict(serial=r['serial'], at=datetime.fromisoformat(r['at']),
                         params=r['payload']['sampling_params']) for r in rows(request_path)]
        returned = {r['serial'] for r in rows(directory/'physical-rpc.jsonl')}
        modes = [r for r in rows(directory/'agent/cumulative_mcmc_events.jsonl')
                 if r.get('event')=='native_public_progress_mode']
        outcome_path = directory/'outcome.json'
        outcome = json.loads(outcome_path.read_text()) if outcome_path.exists() else {}
        counts = dict(public_error_recovery_returned=0, repeat_and_error_returned=0,
                      repeat_without_error_returned=0, raw_native_returned=0)
        interventions = []
        cursor, mode = 0, None
        profile_errors = []
        for request in requests:
            while cursor < len(modes) and datetime.fromisoformat(modes[cursor]['timestamp']) <= request['at']:
                mode = modes[cursor]
                cursor += 1
            error = bool(mode and mode['public_error'])
            repeated = bool(mode and mode['repeated_action'])
            recovery = error or repeated
            expected = dict(temperature=1.,presence_penalty=1.5 if recovery else 0.,
                            top_p=.95 if recovery else 1.,top_k=20 if recovery else -1)
            consistent = all(request['params'][k]==v for k,v in expected.items())
            if not consistent:
                profile_errors.append(request['serial'])
            received = request['serial'] in returned
            if received and consistent:
                counts['public_error_recovery_returned'] += error
                counts['repeat_and_error_returned'] += error and repeated
                counts['repeat_without_error_returned'] += repeated and not error
                counts['raw_native_returned'] += not recovery
            if repeated and not error:
                interventions.append(dict(request_serial=request['serial'],
                    request_at=request['at'].isoformat(),preceding_sample_id=mode['sample_id'],
                    exact_action_output_occurrences=mode['identical_action_output_occurrences'],
                    physical_return_record_present=received,actual_profile_consistent=consistent))
        records.append(dict(task=row['task'],phase=outcome.get('phase','pending'),
            raw_reward=outcome.get('raw_reward'),serialized_requests=len(requests),
            physical_return_records=len(returned),
            incomplete_usage_request_serials=[r['serial'] for r in requests if r['serial'] not in returned],
            independent_whole_trial_audit=checked.get((row['task'],row['arm'])),
            **counts,additional_repetition_interventions=interventions,
            recorded_mode_request_profile_errors=profile_errors))
    result = dict(at=datetime.now(timezone.utc).isoformat(),started_primary_paths=len(records),
        completed_primary_paths=sum(r['phase']=='terminal' for r in records),
        returned_repeat_only_interventions=sum(r['repeat_without_error_returned'] for r in records),
        returned_repeat_error_overlap=sum(r['repeat_and_error_returned'] for r in records),
        all_recorded_profiles_consistent=all(not r['recorded_mode_request_profile_errors'] for r in records),
        records=records,task_gain_proven=False,
        scope='Recorded public mode and serialized/returned request reconciliation only. '
              'Repetition without public error is the additional condition versus frozen210; '
              'overlapping error/repetition already recovers under210. Completed whole-trial '
              'independent signal/density audits reported separately; live records are provisional. '
              'No causal task gain or filled unknown usage.')
    (ART/'native_public_progress_actual_interventions_round236_20261017.json').write_text(
        json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':
    main()
