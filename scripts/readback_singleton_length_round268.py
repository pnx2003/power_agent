"""Completed diagnostic wire and cost replay, without fabricated publications."""
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path

from tokenizers import Tokenizer
from harbor.agents.terminus_2.terminus_json_plain_parser import TerminusJSONPlainParser
from power_agent.code_recipe_sampling_round157 import retained_mass
from scripts.audit_singleton_length_round267 import SupportReplay
from scripts.shared_endpoint_actor_reservations import process_live, snapshot

ART = Path('/cpfs01/pnx/power_agent/artifacts')
DEST = ART/'singleton_length_diagnostic_round265_20261017'


def main():
    run = DEST/'remote148'
    if not (run/'result.json').exists():
        print(json.dumps(dict(ready=False, reason='original_diagnostic_not_terminal')));return
    result = json.loads((run/'result.json').read_text())
    protocol = json.loads((DEST/'protocol.json').read_text())
    fixtures = {r['key']:r for r in json.loads((DEST/'fixtures.json').read_text())['records']}
    events = [json.loads(line) for line in (run/'physical_rpc.jsonl').read_text().splitlines()]
    requests = {e['serial']:e for e in events if e['event'] == 'request'}
    responses = {e['serial']:e for e in events if e['event'] == 'response'}
    groups = defaultdict(list)
    for e in requests.values():groups[e['prefix_key'], e['arm']].append(e)
    tokenizer = Tokenizer.from_file('/cpfs01/models/Qwen/Qwen3.5-35B-A3B/tokenizer.json')
    assert tokenizer.token_to_id('</think>') == 248069
    checks = []
    for record in result['records']:
        key, arm = record['prefix_key'], record['arm']
        fixture = fixtures.get(key)
        prior = fixture['prior_reply_ids'] if fixture else []
        replay = SupportReplay(arm == 'singleton_length_thought_native')
        checkpoint_errors = []
        if fixture:
            meta = fixture['prior_code_meta'];ids, tail = [], []
            for row, top in zip(meta['output_token_logprobs'], meta['output_top_logprobs'], strict=True):
                n = len(ids)
                if n >= 8192 or (replay.early_enabled and n > 0 and n % 1024 == 0
                        and len(tail) == 256 and all(c == 1 for c in tail)):
                    checkpoint_errors.append('checkpoint_after_policy_intervention')
                _, count = retained_mass(top)
                if int(row[1]) not in {int(t[1]) for t in top[:count]}:
                    checkpoint_errors.append('checkpoint_outside_Code_support')
                ids.append(int(row[1]));tail = (tail+[count])[-256:]
            if ids != prior:checkpoint_errors.append('checkpoint_ids')
            replay.last = dict(context=fixture['input_prompt_ids'], ids=ids, tail=tail, trigger=None, trigger_at=None)
        group = groups[key, arm]
        wire = [dict(payload=e['payload'], response=responses[e['serial']]['response']) for e in group]
        cap = len(prior)+2050 if fixture else 4096
        check = replay.audit_reply(wire, None, reply_cap=cap, reply_prefix_ids=prior)
        # This diagnostic persisted its live publication check, but not the
        # flat publication vectors. Recheck wire policy only; never invent a
        # sample to pass the standalone helper's publication comparison.
        errors = [e for e in check['errors'] if e['kind'] != 'unexplained_unpublished_reply']
        new_ids = [int(r[1]) for w in wire for r in w['response']['meta_info']['output_token_logprobs']]
        closed = 248069 in new_ids
        body = new_ids[new_ids.index(248069)+1:] if closed else []
        parsed = TerminusJSONPlainParser().parse_response(tokenizer.decode(
            [i for i in body if i not in [248044, 248046]], skip_special_tokens=False)) if closed else None
        valid = bool(parsed is not None and not parsed.error)
        facts_match = (record['new_tokens'] == record['charged_tokens'] == len(new_ids)
            and record['audit']['returned_tokens'] == len(new_ids)
            and record['natural_thought_close'] == closed
            and record['valid_action_parsed'] == valid
            and record['natural_role_stop'] == any(i in [248044, 248046] for i in new_ids))
        transport_ok = all(responses[e['serial']]['status'] == 200
            and isinstance(e['payload']['input_ids'][0], int) for e in group)
        checks.append(dict(prefix_key=key, arm=arm, early_population=bool(fixture and fixture['first_union_boundary'] < 8192),
            independent_wire_policy_consistent=not errors and not checkpoint_errors and transport_ok,
            errors=errors, checkpoint_errors=checkpoint_errors, facts_match=facts_match,
            original_live_publication_audit=record['audit']['consistent'], publication_rechecked=False,
            native_trigger=check.get('trigger_reason'), native_trigger_at=check.get('trigger_at_reply_tokens'),
            known_new_tokens=len(new_ids), natural_thought_close=closed, valid_action_parsed=valid,
            role_stop=record['natural_role_stop'], command_count=len(parsed.commands) if valid else None,
            nonempty_commands=sum(bool(c.keystrokes.strip()) for c in parsed.commands) if valid else None,
            action_task_complete=parsed.is_task_complete if valid else None,
            returned_Code_body_tokens=len(body),
            natural_close_at_reply_token=len(prior)+new_ids.index(248069)+1 if closed else None))
    paired = []
    for key, fixture in fixtures.items():
        items = {r['arm']:r for r in checks if r['prefix_key'] == key}
        c, b = [items[a] for a in protocol['arms']]
        paired.append(dict(prefix_key=key, early_population=fixture['first_union_boundary'] < 8192,
            candidate_natural_close=c['natural_thought_close'], control_natural_close=b['natural_thought_close'],
            candidate_valid_action=c['valid_action_parsed'], control_valid_action=b['valid_action_parsed']))
    summaries = {}
    for label, items in [('all12', paired), ('early7', [p for p in paired if p['early_population']]),
                         ('same_fallback5', [p for p in paired if not p['early_population']])]:
        summaries[label] = dict(pairs=len(items), **{k:sum(r[k] for r in items) for k in
            ['candidate_natural_close', 'control_natural_close', 'candidate_valid_action', 'control_valid_action']})
    costs = dict(requests=len(requests), responses=len(responses), usage_responses=sum(
        e['status'] == 200 and 'meta_info' in e['response'] for e in responses.values()),
        known_input_tokens=sum(e['response'].get('meta_info', {}).get('prompt_tokens', 0) for e in responses.values()),
        known_output_tokens=sum(e['response'].get('meta_info', {}).get('completion_tokens', 0) for e in responses.values()))
    worker = json.loads((run/'worker.json').read_text())
    dead = not process_live(worker['pid'])
    released = not any(r['owner_pid'] == worker['pid'] for r in snapshot()['reservations'])
    sources_match = all(Path(f['path']).read_bytes() == Path(f['snapshot']).read_bytes() for f in protocol['frozen_files'])
    all_ok = len(checks) == 26 and all(r['independent_wire_policy_consistent'] and r['facts_match']
        and r['original_live_publication_audit'] for r in checks)
    output = dict(at=datetime.now(timezone.utc).isoformat(), ready=all_ok and dead and released and sources_match
            and costs == result['costs'] and costs['requests'] == costs['usage_responses'],
        diagnostic_qualified=result['qualified'], actual_worker_dead=dead, reservation_released=released,
        source_freeze_matches=sources_match, all_wire_and_accounting_checks=all_ok,
        costs=costs, costs_match_original=costs == result['costs'],
        unknown_final_usage_requests=costs['requests']-costs['usage_responses'],
        pair_summaries=summaries, checks=checks, paired=paired, task_gain_proven=False,
        scope='Independent registered checkpoint/support/profile/prefix/charge/body parse replay. '
              'The original live audit checked publication vectors; those vectors were not persisted '
              'by this diagnostic, so this readback does not claim to recheck them. '
              'All12 pairs reported; early7 and same-fallback5 fixed by registered checkpoints. '
              'No model/environment/command/verifier calls, no selected continuation or task-success claim.')
    (ART/'singleton_length_diagnostic_readback_round268_20261017.json').write_text(json.dumps(output, indent=2)+'\n')
    print(json.dumps({k:v for k,v in output.items() if k not in ['checks', 'paired']}))
    print(json.dumps(dict(valid_saved_actions=[r for r in checks if r['prefix_key'] != 'fresh_short' and r['valid_action_parsed']])))


if __name__ == '__main__':main()
