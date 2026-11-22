"""Deduplicate Claude Code research usage; keep it separate from benchmark costs."""
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRANSCRIPTS = Path('/root/.config/power-agent-claude/state/projects/-cpfs01-pnx-power-agent-artifacts-claude-research-context-20261011')
SESSIONS = ['a744a5fc-309b-48b9-ad21-b13e3daff15a', '1fa00dc0-eb2e-4589-8de2-c7aed792aba6',
            '42628952-acbb-44a2-8be1-7f54ed3085d1', 'efcf9a92-c8f9-4da2-9915-1f6f5a2acd29',
            '848920bb-7999-4f76-b7dc-fbe3b625a451']


def main():
    sessions = []
    session_ids = list(SESSIONS)
    fresh_name = 'claude_opus_paired_gain_and_race_fresh_review_20261011'
    fresh_path = ROOT/'artifacts'/(fresh_name+'.json')
    fresh_run = ROOT/'artifacts'/(fresh_name+'_run.json')
    fresh_completed = fresh_run.exists() and json.loads(fresh_run.read_text()).get('status') == 'exited'
    if fresh_completed:
        session_ids.append(json.loads(fresh_path.read_text())['session_id'])
    for session in session_ids:
        messages = {}
        for line in (TRANSCRIPTS/(session+'.jsonl')).open():
            row = json.loads(line)
            if row.get('type') != 'assistant':
                continue
            message = row['message']
            if message.get('usage'):
                messages[message['id']] = message
        totals = defaultdict(lambda: defaultdict(int))
        for message in messages.values():
            usage = message['usage']
            for key in ['input_tokens','output_tokens','cache_read_input_tokens','cache_creation_input_tokens']:
                totals[message['model']][key] += usage.get(key, 0)
            totals[message['model']]['thinking_tokens'] += (usage.get('output_tokens_details') or {}).get('thinking_tokens', 0)
        sessions.append(dict(session_id=session, distinct_response_messages=len(messages),
                             response_usage_by_model={k:dict(v) for k,v in totals.items()}))
    names = ['claude_opus_paired_gain_and_race_review_20261011','claude_fable_research_round4_20261011',
             'claude_opus_skills_code_review_round2_20261011',
             'claude_opus_collector_frozen_review_20261011']
    if fresh_completed:
        names.append(fresh_name)
    estimates = {name:json.loads((ROOT/'artifacts'/(name+'.json')).read_text())['total_cost_usd'] for name in names}
    report = dict(at=datetime.now(timezone.utc).isoformat(), sessions=sessions,
        usage_source='Last recorded usage per unique model-response id in Claude Code transcript. Cancelled Fable-loop usage is included. Unreturned/incomplete transport usage may be missing.',
        cli_list_price_estimates_not_gateway_invoices=True,
        benchmark_trial_usage_scope='External research/code dialogue costs separate from benchmark actor comparisons. Do not sum resumed cumulative estimates across rounds.',
        paired_gain_reviews='Resumed and fresh Opus review returned only mixture; their costs are retained, but neither is a substantive mathematical review.',
        session_list_price_estimates_usd=estimates,
        cancelled_fable_loop_has_no_final_cli_estimate=True)
    path=ROOT/'artifacts/claude_research_usage_20261011.json'
    path.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
