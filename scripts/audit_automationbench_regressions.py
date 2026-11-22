"""Read-only offline audit of stopped v5 trajectories against matched baseline.

Scores saved final worlds only; never calls a model or changes live benchmark
state. The independent evaluator is used after sampling, not for selection.
"""
import json
import argparse
from collections import Counter
from pathlib import Path
import sys

ROOT = Path('/cpfs01/pnx/power_agent')
BENCH = Path('/cpfs01/pnx/co-harness/HarnessForge/external/automationbench-v1.0.6')
RUN = Path('/cpfs01/pnx/automationbench-runs/power-mh-qwen36-baseline-length-v5-20260924')
BASE = Path('/cpfs01/pnx/automationbench-runs/matched-null-v4-20260924/baseline/public-scored-600.json')
sys.path[:0] = [str(ROOT), str(BENCH)]
from automationbench.domains import PUBLIC_DOMAINS, get_combined_dataset
from automationbench.rubric import partial_credit
from automationbench.schema.world import WorldState
from power_agent.automationbench_power import _strip_none_values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--all-decreases', action='store_true',
                        help='Audit every partial-score decrease, not only lost strict successes')
    options = parser.parse_args()
    power = json.loads((RUN/'power-scored.json').read_text())['tasks']
    baseline = {t['name']: t for t in json.loads(BASE.read_text())['tasks']}
    rows = {}
    for row in get_combined_dataset(PUBLIC_DOMAINS):
        info = row['info']
        if isinstance(info, str):
            info = json.loads(info)
        rows[info['task_name']] = info
    losses, anomalies = [], []
    for task in power:
        base = baseline[task['name']]
        trace = json.loads(Path(task['trajectory_file']).read_text())
        selected = trace['selected_turns']
        malformed = [i+1 for i,t in enumerate(selected)
                     if not t['tool_calls'] and '<tool_call>' in t['response_text'].split('</think>')[-1]]
        anomaly = dict(name=task['name'], id=task['id'], score=task['score'],
            baseline=base['score'], malformed_tool_turns=malformed,
            terminal=task['trajectory_terminal'], steps=task['steps'],
            output_tokens=task['output_tokens'], baseline_tokens=base['output_tokens'],
            seconds=task['duration_seconds'], stages=task['sampling_stages'],
            attempts=task['mcmc_attempts'], accepts=task['mcmc_acceptances'],
            root_messages_match=trace['root_messages'] == base['messages'][:len(trace['root_messages'])])
        anomalies.append(anomaly)
        inspect = (task['score'] < base['score']) if options.all_decreases else (base['passed'] and not task['passed'])
        if not inspect:
            continue
        info = _strip_none_values(rows[task['name']])
        state = dict(info=info, initial_state=info['initial_state'], world=WorldState(**trace['final_world']))
        rescored = float(partial_credit(state))
        failures = [x for x in state['_assertion_results']
                    if not x.get('excluded') and not x.get('passed')]
        def assertion_key(item):
            return json.dumps({'type': item['type'], 'params': _strip_none_values(item.get('params', {}))}, sort_keys=True)
        # Satisfied negative assertions can be excluded from the denominator.
        # If power violates one it is a NEW error even though baseline excluded it.
        baseline_checks = {assertion_key(x): x for x in base['assertion_results']}
        newly_failed = [x for x in failures if baseline_checks.get(assertion_key(x), {}).get('passed')]
        recovered = [x for x in state['_assertion_results'] if not x.get('excluded') and x.get('passed')
                     and assertion_key(x) in baseline_checks and not baseline_checks[assertion_key(x)].get('passed')]
        calls = [c for t in selected for c in t['tool_calls']]
        repeats = Counter(json.dumps(c, sort_keys=True) for c in calls)
        tools = [m for t in selected for m in t['tool_messages']]
        tool_errors = []
        for message in tools:
            try:
                payload = json.loads(message.get('content', ''))
            except (ValueError, TypeError):
                continue
            if isinstance(payload, dict) and payload.get('error'):
                tool_errors.append(message)
        writes = [c for c in calls if c['name'] == 'api_fetch'
                  and c['arguments'].get('method') not in ('GET', 'HEAD', 'OPTIONS')]
        base_writes = []
        for message in base['messages']:
            for encoded in message.get('tool_calls', []) or []:
                c = json.loads(encoded) if isinstance(encoded, str) else encoded
                args = c.get('arguments', {})
                if isinstance(args, str):
                    args = json.loads(args)
                if c.get('name') == 'api_fetch' and args.get('method') not in ('GET', 'HEAD', 'OPTIONS'):
                    base_writes.append(args)
        losses.append(dict(**anomaly, rescored=rescored, failed_assertions=failures,
            newly_failed_assertions=newly_failed, recovered_assertions=recovered,
            user_prompt=trace['root_messages'][1]['content'],
            last_response=selected[-1]['response_text'][-2500:] if selected else '',
            writes=writes, baseline_writes=base_writes,
            repeated_calls=[dict(count=n,call=json.loads(c)) for c,n in repeats.most_common() if n>1],
            tool_error_count=len(tool_errors), last_tool_errors=tool_errors[-3:],
            trace=str(Path(task['trajectory_file']))))
    summary = dict(common=len(power),power_pass=sum(t['passed'] for t in power),
        baseline_pass=sum(baseline[t['name']]['passed'] for t in power),
        wins=sum(t['passed'] and not baseline[t['name']]['passed'] for t in power),
        losses=len(losses), malformed_tasks=sum(bool(a['malformed_tool_turns']) for a in anomalies),
        audit_scope='all_partial_decreases' if options.all_decreases else 'lost_strict_successes',
        strict_losses=sum(baseline[t['name']]['passed'] and not t['passed'] for t in power),
        matching_root_messages=sum(a['root_messages_match'] for a in anomalies),
        nonterminal_tasks=sum(not a['terminal'] for a in anomalies),
        step_limit_tasks=sum(a['steps']>=50 for a in anomalies),
        more_partial=sum(t['score']>baseline[t['name']]['score'] for t in power),
        less_partial=sum(t['score']<baseline[t['name']]['score'] for t in power))
    result = dict(summary=summary, regressions=losses, all_task_diagnostics=anomalies)
    output = ROOT/('artifacts/automationbench_v5_partial_decreases_20260926.json' if options.all_decreases
                  else 'artifacts/automationbench_v5_regression_audit_20260926.json')
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(summary))
    for t in ([] if options.all_decreases else losses):
        print(json.dumps({k:t[k] for k in ['id','name','score','rescored','failed_assertions',
            'malformed_tool_turns','terminal','steps','seconds']},ensure_ascii=False))


if __name__ == '__main__':
    main()
