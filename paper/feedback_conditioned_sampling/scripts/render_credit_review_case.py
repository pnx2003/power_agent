"""Collect a fixed paired trajectory and draw it in the manuscript case style."""
import collections
import json
from pathlib import Path

import render_success_cases as style

P = Path(__file__).resolve().parents[1]
R = P.parents[1]
TASK = 'finance.credit_limit_review'
SEED = 3102


def collect():
    data = dict(task=TASK, seed=SEED, trajectories={})
    for arm in ['matched_static', 'fcd']:
        folder = R/'artifacts/paper_confirmation_round628_20261121/jobs'/(
            f'p0_automation_{arm}_s{SEED}_stratified120_009')
        source = folder/'selected_results.json'
        raw = next(t['raw'] for t in json.loads(source.read_text())['tasks']
                   if t['name'] == TASK)
        pending, events = {}, []
        for index, message in enumerate(raw['completion']):
            for call in message.get('tool_calls', []) or []:
                call = json.loads(call) if isinstance(call, str) else call
                function = call.get('function', call)
                args = function.get('arguments', {})
                args = json.loads(args) if isinstance(args, str) else args
                pending[call['id']] = dict(tool=function['name'], arguments=args)
            if message.get('role') == 'tool':
                events.append(dict(completion_index=index,
                    **pending[message['tool_call_id']], result=message['content']))
        checks = [c for c in raw['_assertion_results'] if not c.get('excluded')]
        states = [json.loads(line) for line in (folder/'research_replies.jsonl').open()]
        states = [dict(request_ordinal=s['request_ordinal'], plan=s['progress_plan'])
                  for s in states if s.get('scenario') == TASK]
        data['trajectories'][arm] = dict(source=str(source), events=events,
            task_reward=raw['partial_credit'], turns=raw['num_turns'],
            stop_condition=raw['stop_condition'], checks=checks,
            passed=sum(c['passed'] for c in checks), total=len(checks), states=states)
    static = data['trajectories']['matched_static']
    failed = [e for e in static['events'] if e['tool'] == 'api_fetch'
              and e['arguments'].get('url') == 'https://api.zoho.com/desk/v1/contacts'
              and 'Unknown API URL' in e['result']]
    counts = collections.Counter(json.dumps(e['arguments'], sort_keys=True) for e in failed)
    data['identical_404_calls'] = max(counts.values())
    assert data['identical_404_calls'] == 34
    assert (static['passed'], static['total']) == (0, 5)
    assert (data['trajectories']['fcd']['passed'], data['trajectories']['fcd']['total']) == (3, 5)
    (P/'data/credit_review_case.json').write_text(json.dumps(data, indent=2)+'\n')
    return data


def draw(data):
    style.H = 6.90
    fig, ax = style.canvas()
    t, box, doc, arrow = style.text, style.rect, style.document, style.arrow
    style.panel(ax, .08, 6.72, 'Credit-limit review',
                'AutomationBench · Qwen3.5 · seed 3102')
    t(ax, .35, .74, 'Task', bold=True, color=style.BLUE)
    t(ax, 1.15, .74, 'Review customer credit limits; update the sheet and email the credit committee.', size=9.1)
    t(ax, .37, 1.27, 'Matched static: persistent failure', bold=True, color=style.MUTED)
    t(ax, 6.17, 1.27, 'FCD: a different resource-discovery route', bold=True, color=style.BLUE)

    doc(ax, .35, 1.72, 5.20, 3.48, 'Same request, same public failure')
    t(ax, .55, 2.32, 'GET api.zoho.com\n    /desk/v1/contacts', size=8.0, mono=True)
    t(ax, .55, 3.22, '404: Unknown API URL', size=8.1, mono=True, color=style.RUST)
    box(ax, .55, 3.85, 4.80, .58, '#FBF0ED', edge='#D8B5AB', r=.03)
    t(ax, 2.95, 3.99, f'Identical failed call × {data["identical_404_calls"]}',
      size=10.0, bold=True, color=style.RUST, ha='center')
    t(ax, .55, 4.58, 'Guessed sheet IDs also return\n“not found”.', size=8.4, color=style.MUTED)

    for x, title in [(6.15, 'Discover the actual file'),
                     (10.05, 'Read the task data'),
                     (13.95, 'Execute the workflow')]:
        doc(ax, x, 1.72, 3.62, 3.48, title)
    t(ax, 6.34, 2.35, 'GET /drive/v3/files', size=7.6, mono=True)
    t(ax, 6.34, 2.96, 'Query names containing\n“Credit” or “credit limit”.', size=8.5)
    t(ax, 6.34, 4.00, 'Credit Review', size=9.2, bold=True, color=style.TEAL)
    t(ax, 6.34, 4.44, 'id: ss_credit_review', size=7.3, mono=True, color=style.TEAL)
    t(ax, 10.24, 2.35, 'GET /spreadsheets/\nss_credit_review', size=7.4, mono=True)
    t(ax, 10.24, 3.37, 'Read customer-credit rows\nthrough /values/.', size=8.4)
    t(ax, 10.24, 4.43, 'Use a discovered resource.', size=8.5, color=style.TEAL)
    t(ax, 14.14, 2.35, 'Sheet update recorded;\ncommittee email: SENT.', size=8.8, color=style.TEAL)
    t(ax, 14.14, 3.42, 'Some required notification\ncontent remains incorrect.', size=8.4, color=style.MUTED)
    t(ax, 14.14, 4.43, 'Partial success', size=9.3, bold=True, color=style.TEAL)
    arrow(ax, 9.79, 3.50, 10.03, 3.50)
    arrow(ax, 13.69, 3.50, 13.93, 3.50)

    for x, w, arm, fill, color in [(.35, 5.20, 'matched_static', 'white', style.MUTED),
                                   (6.15, 11.42, 'fcd', style.MINT, style.TEAL)]:
        row = data['trajectories'][arm]
        box(ax, x, 5.38, w, .56, fill, r=.02)
        label = '50 turns · cutoff' if arm == 'matched_static' else '25 turns · ended with a final response'
        t(ax, x+.18, 5.53, label, size=8.8, color=color)
        t(ax, x+w-.18, 5.51, f'{row["passed"]}/{row["total"]} checks',
          size=9.4, bold=True, color=color, ha='right')
    t(ax, .43, 6.20, 'Recorded paired executions; selected steps are abbreviated. The comparison does not isolate an individual intervention.',
      size=8.4, color=style.MUTED)
    style.save(fig, 'credit_review_case')


if __name__ == '__main__':
    draw(collect())
