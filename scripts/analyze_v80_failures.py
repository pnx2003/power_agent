"""Summarize retained v80 public trace evidence and distinguish causes from hypotheses."""

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path


ROOT = Path('/cpfs01/pnx/power_agent')


def analyze():
    rows = json.loads((ROOT/'artifacts/v80_trace_diagnosis_20261009.json').read_text())['tasks']
    comparison = json.loads((ROOT/'artifacts/v80_guide_full89_final_comparison_20261009.json').read_text())
    stop_groups = {}
    for reason in ('total_returned_decode_limit', 'retained_action_turn_limit'):
        group = [r for r in rows if reason in r['stop']]
        stop_groups[reason] = dict(tasks=len(group), passed=sum(r['reward'] == 1 for r in group),
            pure_poll_turns=sum(r['poll_turns'] for r in group), task_names=[r['task'] for r in group])
    regressions = [r for r in rows if r['regression']]
    breakdown = Counter('turn_cap' if 'retained_action_turn_limit' in r['stop'] else
        'token_cap' if 'total_returned_decode_limit' in r['stop'] else 'declared_complete_but_failed'
        for r in regressions)
    cases = {
        'compile-compcert': dict(observed='42 of 80 turns were pure polls. Last build output finished before the turn cap; no subsequent installation or requirement check.', inference='The cap directly prevented further completion work; eventual correctness remains unproven.'),
        'rstan-to-pystan': dict(observed='49 of 80 turns were pure polls. Sampling was still progressing at the turn cap.', inference='The cap interrupted running work; eventual correctness remains unproven.'),
        'caffe-cifar-10': dict(observed='40 of 80 turns were pure polls; download remained active at the turn cap.', inference='Waiting consumed the same allowance as edits and checks.'),
        'build-pmars': dict(observed='Declared complete after build checks; original task also explicitly requires the debugger to work. No debugger check in the final evidence.', inference='A missing public requirement check is plausible; no claim that this alone caused the grade.'),
        'large-scale-text-editing': dict(observed='Public test modified the source input.csv; the agent expected grading to restore it.', inference='Disposable test fixtures would prevent this observed mutation; final grader causality is not established.'),
        'polyglot-c-py': dict(observed='Three capped responses had no executable commands; all 65536 output tokens were consumed in six turns.', inference='Long analysis and invalid proposals left little executable progress.'),
        'financial-document-processor': dict(observed='Produced three invoice records and declared complete after narrow checks. Original requirements also describe content classification and amount precedence.', inference='Completion review should cover the original contract; the specific grading mismatch is unverified.'),
    }
    by_task = {r['task']: r for r in rows}
    for task, case in cases.items():
        row = by_task[task]
        case.update(tokens=row['tokens'], turns=row['turns'], pure_polls=row['poll_turns'], stop=row['stop'])
    return dict(at=datetime.now(timezone.utc).isoformat(), total_tasks=len(rows),
        current=comparison['full_guide_summary'], historical=comparison['historical_baseline_summary'],
        matched_scored=comparison['matched_scored'], comparison_caveat=comparison['comparison_caveat'],
        stop_groups=stop_groups, regression_breakdown=dict(breakdown),
        capped_non_action_responses=sum(r['non_action_capped_turns'] for r in rows),
        tasks_with_capped_non_action_responses=sum(r['non_action_capped_turns'] > 0 for r in rows),
        infrastructure_errors=comparison['error_tasks'], cases=cases,
        experience_attribution='Some regressions have an empty static guide; these failures cannot all be attributed to misleading experience. New plain/adaptive arms isolate conditional lessons under the repaired common policy.',
        changes=['Exclude pure polls from the 128 meaningful-action allowance, retaining the total token and time caps.',
                 'Use concise action guidance and an 8192-token per-response ceiling; warn below 8192 remaining total tokens. This is not a hard finishing reservation.',
                 'Use original-task public completion review once in both arms and charge it to the same total budget.',
                 'Inject frozen training lessons only when their conditions match observed public output; plain control retrieves none.',
                 'Rotate configured mirrors on failed image pulls instead of deliberately switching to direct Docker Hub. Docker itself may still attempt upstream fallback; live infrastructure effectiveness needs validation.'],
        validation='Unit checks plus a 24-trial development pilot on hosts 145 and 152. No improved-accuracy or held-out claim before results.')


if __name__ == '__main__':
    report = analyze()
    output = ROOT/'artifacts/v80_failure_analysis_20261009.json'
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False)+'\n')
    print(json.dumps(dict(report=str(output), stop_groups=report['stop_groups'],
        regression_breakdown=report['regression_breakdown'],
        capped_non_action_responses=report['capped_non_action_responses']), ensure_ascii=False))
