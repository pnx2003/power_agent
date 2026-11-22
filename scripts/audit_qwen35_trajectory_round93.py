"""Read-only audit of MH candidates, executed actions and paired public traces."""
import json
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter
import statistics
import sys

ROOT = Path('/cpfs01/pnx/power_agent')
sys.path[:0] = [str(ROOT), '/cpfs01/pnx/terminal-bench-2-1']
from tokenizers import Tokenizer
from harbor.agents.terminus_2.terminus_json_plain_parser import TerminusJSONPlainParser
from power_agent.public_repair_memory_round71 import error_classes

TAG = 'qwen35_round90_20261014'
OUTPUT = ROOT / 'artifacts/qwen35_trajectory_audit_round93_20261014.json'


def main():
    artifacts = ROOT / 'artifacts'
    manifest = json.loads((artifacts / ('tb21_full80k_manifest_' + TAG + '.json')).read_text())
    analysis = json.loads((artifacts / ('tb21_full80k_analysis_' + TAG + '.json')).read_text())
    tokenizer = Tokenizer.from_file('/cpfs01/models/Qwen/Qwen3.5-35B-A3B/tokenizer.json')
    parser = TerminusJSONPlainParser()

    def parse(text):
        content = text.split('</think>', 1)[-1].replace('<|im_end|>', '').strip()
        result = parser.parse_response(content)
        return dict(error=result.error, commands=[dict(keystrokes=c.keystrokes, duration=c.duration)
                                                  for c in result.commands])

    def commands_only(parsed):
        return [c['keystrokes'] for c in parsed['commands']]

    def samples(directory):
        file = directory / 'agent/cumulative_mcmc_events.jsonl'
        if not file.exists():
            return []
        events = (json.loads(line) for line in file.read_text().splitlines())
        return [event for event in events if event.get('event') == 'sample']

    by = {}
    for row in manifest['rows']:
        if row['stage'] != 'full89':
            continue
        file = Path(row['outcome'])
        if not file.exists():
            continue
        outcome = json.loads(file.read_text())
        if outcome.get('phase') == 'terminal':
            by[row['task'], row['arm']] = (row, outcome)
    records = []
    pairs = []
    for task in analysis['official_score_pairs']['tasks']:
        method_row, method = by[task, 'full_semantic80k']
        base_row, base = by[task, 'base80k']
        method_samples = samples(Path(method_row['outcome']).parent)
        base_samples = samples(Path(base_row['outcome']).parent)
        meta = method['actor_metadata']['metadata']
        mh = meta['tb21_round61']['local_prefix_records']
        parsed_method = [parse(s['response']) for s in method_samples]
        parsed_base = [parse(s['response']) for s in base_samples]
        same_prefix = 0
        for x, y in zip(parsed_method, parsed_base):
            if x['commands'] != y['commands']:
                break
            same_prefix += 1
        pair = dict(task=task, method_reward=method['raw_reward'], base_reward=base['raw_reward'],
            method_executed_batches=len(method_samples), base_executed_batches=len(base_samples),
            common_initial_action_batches=same_prefix, MH_events=len(mh),
            method_physical_RPC=method['physical_RPC'], base_physical_RPC=base['physical_RPC'],
            costs_complete=bool(method['output_charge_verified'] and base['output_charge_verified']),
            method_outcome=method_row['outcome'], base_outcome=base_row['outcome'],
            base_action_trace=[dict(sample_id=s['sample_id'], commands=v['commands'],
                public_error_text_types=sorted(error_classes(s['terminal_output'])),
                public_output_excerpt=s['terminal_output'][-1200:]) for s,v in zip(base_samples,parsed_base)],
            method_action_trace=[dict(sample_id=s['sample_id'], commands=v['commands'],
                public_error_text_types=sorted(error_classes(s['terminal_output'])),
                public_output_excerpt=s['terminal_output'][-1200:]) for s,v in zip(method_samples,parsed_method)])
        pairs.append(pair)
        for event in mh:
            primary = parse(tokenizer.decode(event['primary_ids'], skip_special_tokens=False))
            proposal = parse(tokenizer.decode(event['proposal_ids'], skip_special_tokens=False))
            chosen_ids = event['proposal_ids'] if event['accepted'] else event['primary_ids']
            matches = [(i,s) for i,s in enumerate(method_samples)
                       if s['sample_id'] == event['generation'] and s['completion_token_ids'] == chosen_ids]
            if not matches:
                matches = [(i,s) for i,s in enumerate(method_samples) if s['completion_token_ids'] == chosen_ids]
            linked = len(matches) == 1
            position, sample = matches[0] if linked else (None, None)
            before = error_classes(sample['input_prompt']) if linked else set()
            after = error_classes(sample['terminal_output']) if linked else set()
            following = method_samples[position:position+3] if linked else []
            later = set().union(*(error_classes(s['terminal_output']) for s in following)) if following else set()
            record = dict(task=task, generation=event['generation'], accepted=event['accepted'],
                primary_B=event['primary_B'], proposal_B=event['proposal_B'],
                chosen_B=event['proposal_B'] if event['accepted'] else event['primary_B'],
                log_accept=event['log_accept'], primary=primary, proposal=proposal,
                primary_native_tokens=len(event['primary_ids']), proposal_native_tokens=len(event['proposal_ids']),
                same_command_text=commands_only(primary)==commands_only(proposal),
                same_commands_and_waits=primary['commands']==proposal['commands'],
                changed_executed_commands=bool(linked and event['accepted'] and commands_only(primary)!=commands_only(proposal)),
                selected_native_ids_link_to_executed_sample=linked,
                candidate_tools_executed_before_selection=event['candidate_tools_executed'],
                primary_status=event['primary_status'], proposal_status=event['proposal_status'],
                public_error_text_before=sorted(before), public_error_text_after=sorted(after),
                original_error_text_types_absent_immediately=bool(before) and not before.intersection(after),
                original_error_text_types_absent_in_next_up_to3_outputs=bool(before) and not before.intersection(later),
                later_outputs_observed=len(following), outcome=method_row['outcome'],
                unselected_candidate_effect='unknown; candidate not executed',
                local_success_not_inferred_from_text_disappearance=True)
            if linked:
                record.update(sample_id=sample['sample_id'], public_before=sample['input_prompt'][-1600:],
                    public_after=sample['terminal_output'][-1600:],
                    next_public_outputs=[s['terminal_output'][-1000:] for s in following[1:]])
            records.append(record)
    linked = [r for r in records if r['selected_native_ids_link_to_executed_sample']]
    exact = [r for r in records if r['same_commands_and_waits']]
    worse = [r for r in records if r['proposal_B'] < r['primary_B']]
    summary = dict(at=datetime.now(timezone.utc).isoformat(), paired_tasks=len(pairs),
        method_successes=sum(p['method_reward']==1 for p in pairs), base_successes=sum(p['base_reward']==1 for p in pairs),
        saved_MH_events=len(records), method_tasks_with_MH=sum(p['MH_events']>0 for p in pairs),
        accepted=sum(r['accepted'] for r in records), lower_B_proposals=len(worse),
        lower_B_accepted=sum(r['accepted'] for r in worse),
        identical_command_text=sum(r['same_command_text'] for r in records),
        identical_commands_and_waits=len(exact), changed_executed_command_sets=sum(r['changed_executed_commands'] for r in records),
        selected_ID_links=len(linked), unresolved_ID_links=len(records)-len(linked),
        immediate_error_text_disappearance=sum(r['original_error_text_types_absent_immediately'] for r in linked),
        median_absolute_B_difference=statistics.median(abs(r['primary_B']-r['proposal_B']) for r in records) if records else None,
        candidate_tools_executed_before_selection=sum(r['candidate_tools_executed_before_selection'] for r in records),
        interpretation_limits=['Only already scored paired tasks; no ongoing trajectory mutations.',
            'Public screen error text can disappear through scrolling or replacement; not a validated recovery rate.',
            'Discarded candidates were not executed; no counterfactual success or causal MH gain estimate.',
            'Same command sets can have different reasoning and affect later policy context.'])
    OUTPUT.write_text(json.dumps(dict(summary=summary,pairs=pairs,MH_events=records),indent=2)+'\n')
    print(json.dumps(summary),flush=True)
    for task in ['code-from-image','bn-fit-modify','break-filter-js-from-html','build-cython-ext']:
        pair=next((p for p in pairs if p['task']==task),None)
        if pair:
            print(json.dumps({k:v for k,v in pair.items() if k not in ['base_action_trace','method_action_trace']}),flush=True)
    print('OUTPUT',str(OUTPUT),flush=True)


if __name__=='__main__':
    main()
