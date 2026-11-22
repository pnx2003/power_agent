"""Check completed runs against their actual requests and same-forward densities."""
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys

ROOT = Path('/cpfs01/pnx/power_agent')
sys.path[:0] = [str(ROOT), '/cpfs01/pnx/terminal-bench-2-1']
from power_agent.code_recipe_sampling_round157 import retained_mass
from scripts.tb21_code_recipe_pilot_round158 import ART, MANIFEST, TAG, analyze
from scripts.tb21_grounded_repair_round73 import write


def rows(path):
    if path.exists():
        for line in path.read_text().splitlines():
            yield json.loads(line)


def main(manifest_path=None, analysis=None, output_path=None):
    analysis = analyze() if analysis is None else analysis
    manifest = json.loads((manifest_path or MANIFEST).read_text())
    records = []
    costs = dict(requests=0, responses=0, known_input_tokens=0, known_output_tokens=0)
    for row in manifest['rows']:
        path = Path(row['outcome'])
        outcome = json.loads(path.read_text()) if path.exists() else {}
        if outcome.get('phase') != 'terminal':
            continue
        directory = path.parent
        wire = list(rows(directory / 'physical-rpc.jsonl'))
        samples = [e for e in rows(directory / 'agent/cumulative_mcmc_events.jsonl') if e.get('event') == 'sample']
        steps = list(rows(directory / 'agent/code_recipe_steps_round157.jsonl'))
        errors = []
        recipe = row['arm'] != 'native_stats'
        all_ids, all_q = [], []
        modes = {}
        for response in wire:
            params = response.get('sampling_params') or {}
            mode = f"T={params.get('temperature')},presence={params.get('presence_penalty')}"
            modes[mode] = modes.get(mode, 0) + 1
            allowed = {'native_stats': {(1., 0.)}, 'code_recipe': {(.6, 0.)},
                       'general_recipe': {(1., 1.5)}, 'feedback_recipe': {(.6, 0.), (1., 1.5)}}[row['arm']]
            if (params.get('temperature'), params.get('presence_penalty')) not in allowed:
                errors.append(dict(kind='wrong_policy_mode', serial=response['serial']))
            expected = dict(top_p=.95 if recipe else 1., top_k=20 if recipe else -1,
                            min_p=0., repetition_penalty=1., sampling_seed=None)
            if any(k not in params or params[k] != v for k, v in expected.items()):
                errors.append(dict(kind='wrong_sampling_params', serial=response['serial']))
            if (response.get('top_logprobs_num') != 64 or response.get('scalar_input') is not True
                    or response.get('require_reasoning') is not True or response.get('action_schema') is not None):
                errors.append(dict(kind='wrong_transport', serial=response['serial']))
            meta = response['usage']
            raw = meta.get('output_token_logprobs', [])
            tops = meta.get('output_top_logprobs', [])
            if len(raw) != len(tops):
                errors.append(dict(kind='misaligned_telemetry', serial=response['serial']))
                continue
            ids, q = [], []
            for sampled, top in zip(raw, tops):
                mass, count = retained_mass(top) if recipe else (1., len(top))
                if recipe and sampled[1] not in {entry[1] for entry in top[:count]}:
                    errors.append(dict(kind='sample_outside_support', serial=response['serial']))
                ids.append(sampled[1])
                q.append(sampled[0] - math.log(mass))
            all_ids.append(ids)
            all_q.append(q)
        cursor = 0
        checked = 0
        previous_terminal_output = ''
        for sample in samples:
            match = next((i for i in range(cursor, len(all_ids)) if all_ids[i] == sample['completion_token_ids']), None)
            if match is None:
                errors.append(dict(kind='published_tokens_not_in_wire', sample=sample['sample_id']))
                continue
            cursor = match + 1
            if row['arm'] == 'feedback_recipe':
                from power_agent.feedback_recipe_round161 import feedback_parameters
                # The active exact-token loop calls _context_for_state before
                # generation and reads turn.terminal_output. Parser-error prose
                # is an observation with no executed tool output, not that signal.
                required, _ = feedback_parameters(previous_terminal_output)
                actual = wire[match].get('sampling_params') or {}
                if any(actual.get(key) != value for key, value in required.items()):
                    errors.append(dict(kind='feedback_schedule_replay', sample=sample['sample_id'], expected=required,
                                       actual={key: actual.get(key) for key in required}))
            for key in ['proposal_logprobs', 'base_logprobs']:
                if (len(sample[key]) != len(all_q[match]) or any(
                        not math.isclose(a, b, abs_tol=1e-10) for a, b in zip(sample[key], all_q[match]))):
                    errors.append(dict(kind='published_density', sample=sample['sample_id'], key=key))
            checked += 1
            previous_terminal_output = sample.get('terminal_output', '')
        if len(steps) != len(wire):
            errors.append(dict(kind='returned_calls_without_completed_density_record', wire=len(wire), steps=len(steps)))
        rpc = outcome.get('physical_RPC') or {}
        for key in costs:
            costs[key] += rpc.get(key, 0)
        records.append(dict(task=row['task'], arm=row['arm'], samples_checked=checked,
                            returned_calls=len(wire), density_records=len(steps),
                            returned_policy_modes=modes,
                            returned_recovery_calls=sum(1 for w in wire if
                                (w.get('sampling_params') or {}).get('temperature') == 1. and
                                (w.get('sampling_params') or {}).get('presence_penalty') == 1.5)
                                if row['arm'] == 'feedback_recipe' else None,
                            requests_without_returned_mode=rpc.get('requests', 0)-len(wire), errors=errors))
    result = dict(at=datetime.now(timezone.utc).isoformat(), terminal_checked=len(records),
                  all_checked_consistent=all(not r['errors'] for r in records) if records else None,
                  complete=analysis['complete'], comparison=analysis.get('comparison', analysis.get('comparisons')), costs=costs,
                  unknown_final_usage_requests=costs['requests'] - costs['responses'], records=records,
                  scope='Completed logical runs only; official efficacy remains separate from transport/density correctness.')
    write(output_path or (ART / 'code_recipe_mechanism_audit_round158_20261016.json'), result)
    print(json.dumps({k: v for k, v in result.items() if k != 'records'}, indent=2))
    return result


if __name__ == '__main__':
    main()
