"""Reconcile development/independent validation with the original89-task scope."""
from datetime import datetime, timezone
import json
from pathlib import Path


ROOT = Path('/cpfs01/pnx/power_agent')
ART = ROOT/'artifacts'


def main():
    protocol = json.loads((ART/'sampling_feedback_confirmation_protocol_round235_20261017.json').read_text())
    original = json.loads((ROOT/protocol['source_original89']).read_text())
    development = json.loads((ART/'tb21_manifest_qwen35_native_feedback_screen_round215_20261017.json').read_text())
    original_tasks = {r['task'] for r in original['rows']}
    development_tasks, independent_tasks = set(development['tasks']), set(protocol['tasks'])
    assert len(original_tasks)==89 and not development_tasks & independent_tasks
    missing = sorted(original_tasks-development_tasks-independent_tasks)
    assert len(missing)==6
    endpoint_assignment = []
    for task in missing:
        row = next(r for r in original['rows'] if r['task']==task)
        endpoint = row['endpoint'].replace('109.22.128.147','109.22.128.148')
        endpoint_assignment.append(dict(task=task,endpoint=endpoint,
            original_configuration=row['configuration'],original_metadata_seed=row['seed']))
    result = dict(at=datetime.now(timezone.utc).isoformat(),original_tasks=89,
        development_tasks=len(development_tasks),independent_tasks=len(independent_tasks),
        current_planned_union=len(development_tasks|independent_tasks),
        uncovered_tasks=missing,uncovered_endpoint_assignment=endpoint_assignment,
        additional_selected_method_and_fresh_reference_runs=18,
        independent67_alone_can_complete_goal=False,
        selected_candidate=None,coverage_model_calls=0,coverage_environment_calls=0,
        scope='Scope reconciliation only. Original89 is unchanged. The6 historical pilot '
              'tasks are not held-out independent confirmation and cannot be pooled into '
              'the registered67-task statistical test. A selected frozen method still needs '
              'fresh method/Native/Code coverage on these6 before full-suite completion. '
              'No historical pilot score substitutes for a fresh selected-policy result.')
    (ART/'feedback_full_suite_coverage_round246_20261017.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':
    main()
