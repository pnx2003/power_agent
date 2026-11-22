"""Actual scalar request flags, post-thinking JSON and sampled token densities."""
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys

ROOT = Path('/cpfs01/pnx/power_agent')
sys.path[:0] = [str(ROOT), '/cpfs01/pnx/terminal-bench-2-1']
from power_agent.structured_action_sampling_round152 import ACTION_SCHEMA
from harbor.agents.terminus_2.terminus_json_plain_parser import TerminusJSONPlainParser

ART = ROOT / 'artifacts'
TAG = 'qwen35_structured_action_pilot_round153_20261016'


def lines(path):
    if path.exists():
        with path.open() as stream:
            for line in stream:
                yield json.loads(line)


def main():
    manifest = json.loads((ART / ('tb21_manifest_' + TAG + '.json')).read_text())
    records = []
    for row in manifest['rows']:
        path = Path(row['outcome'])
        outcome = json.loads(path.read_text()) if path.exists() else {}
        if outcome.get('phase') != 'terminal':
            continue
        wire = list(lines(path.parent / 'physical-rpc.jsonl'))
        samples = [e for e in lines(path.parent / 'agent/cumulative_mcmc_events.jsonl') if e.get('event') == 'sample']
        errors = []
        structured = row['arm'] == 'structured_action'
        for response in wire:
            if response.get('scalar_input') is not True:
                errors.append(dict(kind='request_not_scalar', serial=response['serial']))
            schema = response.get('action_schema')
            if structured:
                if response.get('require_reasoning') is not True or schema is None or json.loads(schema) != ACTION_SCHEMA:
                    errors.append(dict(kind='request_reasoning_or_schema', serial=response['serial']))
            elif schema is not None:
                errors.append(dict(kind='schema_in_native_control', serial=response['serial']))
        checked = 0
        stop_with_close = 0
        incomplete_with_close = 0
        without_close = 0
        cursor = 0
        for sample in samples:
            ids = sample['completion_token_ids']
            matching = next((i for i in range(cursor, len(wire)) if [p[1] for p in wire[i]['usage'].get('output_token_logprobs', [])] == ids), None)
            if matching is None:
                errors.append(dict(kind='no_matching_native_response', sample=sample['sample_id']))
                continue
            cursor = matching + 1
            response = wire[matching]
            lp = [p[0] for p in response['usage']['output_token_logprobs']]
            if not (len(lp) == len(sample['proposal_logprobs']) == len(sample['base_logprobs'])) or any(
                    not math.isclose(p, q, abs_tol=1e-12) or not math.isclose(p, b, abs_tol=1e-12)
                    for p, q, b in zip(lp, sample['proposal_logprobs'], sample['base_logprobs'])):
                errors.append(dict(kind='published_density', sample=sample['sample_id']))
            checked += 1
            if 248069 not in ids:
                without_close += 1
            elif response['usage']['finish_reason']['type'] == 'stop':
                stop_with_close += 1
                if structured:
                    try:
                        json.loads(sample['response'])
                    except ValueError:
                        errors.append(dict(kind='completed_body_not_JSON', sample=sample['sample_id']))
                    parsed = TerminusJSONPlainParser().parse_response(sample['response'])
                    if parsed.error:
                        errors.append(dict(kind='completed_body_parser_error', sample=sample['sample_id'], error=parsed.error))
            else:
                incomplete_with_close += 1
        rpc = outcome.get('physical_RPC') or {}
        records.append(dict(task=row['task'], arm=row['arm'], reward=outcome.get('raw_reward'),
                            resources=outcome.get('actual_resources_verified'), cleanup=outcome.get('cleanup_complete'),
                            physical_RPC=rpc, actor_output_charge=outcome.get('output_charge'),
                            billing=outcome.get('output_charge_verified'), returned_wire_responses=len(wire),
                            published_samples_checked=checked, received_responses_without_published_sample=len(wire)-checked,
                            stopped_with_thinking_close=stop_with_close, unfinished_with_thinking_close=incomplete_with_close,
                            samples_without_thinking_close=without_close,
                            known_output_tokens=sum(r['usage'].get('completion_tokens', 0) for r in wire),
                            errors=errors))
    structured_records = [r for r in records if r['arm'] == 'structured_action']
    result = dict(at=datetime.now(timezone.utc).isoformat(), planned=len(manifest['rows']), terminal_checked=len(records),
                  all_checked_consistent=all(not r['errors'] for r in records) if records else None, records=records,
                  structured_trials_checked=len(structured_records),
                  all_structured_mechanisms_checked_consistent=all(not r['errors'] for r in structured_records) if structured_records else None,
                  retained_infrastructure_attempts=manifest.get('infrastructure_attempts', []),
                  scope='Completed logical trials only. Verify actual scalar flags/schema, sampled IDs and grammar-reference logprobs. Only responses that both close thinking and stop are required to be complete action JSON; timeouts and unclosed thinking are separate. No task gain inferred from format.')
    path = ART / 'structured_action_mechanism_audit_round154_20261016.json'
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, indent=2) + '\n')
    temporary.replace(path)
    print(json.dumps({k: v for k, v in result.items() if k not in ['records', 'retained_infrastructure_attempts', 'scope']}, indent=2))
    return result


if __name__ == '__main__':
    main()
