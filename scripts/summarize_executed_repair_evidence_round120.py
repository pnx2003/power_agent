"""Summarize actual executed branches and all retained inference attempts.

Official outcomes are analysis-only. Missing results and unreturned generation
usage stay unknown; reused responses incur no second model call.
"""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re

ROOT = Path('/cpfs01/pnx/power_agent')
ART = ROOT / 'artifacts'
OUT = ART / 'executed_repair_evidence_round120_20261015.json'
PANELS = [
    'historical_repair_rollouts_round111_20261015',
    'historical_repair_rollouts_format_readback_round111_20261015',
    'heap_original_transport_recovery_round119_20261015',
    'heap_original_format_readback_round119_20261015',
    'bn_cached_replay_round121_20261015',
    'same_state_official_value_round116_20261015',
]


def main():
    roots = {ART / name for name in PANELS}
    roots.update(p for p in ART.glob('same_state_official_value_round116_20261015_*') if p.is_dir())
    trials, calls = [], []
    for root in sorted(roots):
        for file in sorted(root.rglob('result.json')):
            r = json.loads(file.read_text())
            row = {key: r.get(key) for key in [
                'task', 'phase', 'cleanup_complete', 'valid_comparison',
                'public_prefix_witness_verified', 'verified_public_lines',
                'all_branches_stopped_before_verifier', 'official_verifier_rewards',
            ]}
            row.update(source=str(file), panel=root.name, branches=[])
            row['all_initial_actions_evaluated'] = (len(r.get('branches', [])) == 3
                and all(b.get('public_steps') for b in r['branches']))
            row['all_requested_followups_evaluated'] = row['all_initial_actions_evaluated'] and all(
                b['public_steps'][0]['exit_code']==0 or any(s['depth']==1 for s in b['public_steps'])
                for b in r.get('branches', []))
            resources = file.parent / 'resource-readback.jsonl'
            if resources.exists():
                readings = [json.loads(line) for line in resources.read_text().splitlines() if line]
                row['resource_readings'] = len(readings)
                row['all_recorded_resources_match'] = bool(readings) and all(
                    item.get('passed') and item.get('actual') == item.get('expected') for item in readings)
            for branch in r.get('branches', []):
                b = dict(role=branch['role'], continuation_valid=branch.get('continuation_valid'),
                         followup_invalid=branch.get('followup_invalid'),
                         public_steps=[dict(depth=s['depth'], exit_code=s['exit_code'])
                                       for s in branch.get('public_steps', [])])
                for key in ['public_before_continuation', 'public_after_continuation']:
                    if key in branch:
                        probe = branch[key]
                        b[key] = dict(exit_code=probe.get('exit_code'),
                                      format_ok='PUBLIC_FORMAT_OK' in probe.get('stdout', ''),
                                      output=probe.get('stdout', ''))
                row['branches'].append(b)
            if root.name == PANELS[-1]:
                row['verifier_match_counts'] = {}
                for stdout in root.glob('grades/*/verifier/test-stdout.txt'):
                    match = re.search(r'E\s+assert (\d+) > (\d+)', stdout.read_text())
                    if match:
                        row['verifier_match_counts'][stdout.parent.parent.name] = dict(
                            matches=int(match[1]), required_strictly_above=int(match[2]))
                if r.get('valid_comparison'):
                    assert r['all_branches_stopped_before_verifier'] and r['public_prefix_witness_verified']
                    assert row['resource_readings'] == 4 and row['all_recorded_resources_match']
                    assert len(r['official_verifier_rewards']) == 3
                    for grade in r['official_verifier_rewards']:
                        assert grade['all_model_calls_already_stopped'] and grade['verifier_stdout_exists']
                        reward = root / 'grades' / grade['role'] / 'verifier' / 'reward.txt'
                        assert float(reward.read_text()) == grade['rewards']['reward']
            if root.name == 'bn_cached_replay_round121_20261015' and r.get('cleanup_complete'):
                protocol=json.loads((root/'protocol.json').read_text())
                cached=[json.loads(p.read_text()) for p in file.parent.glob('*generation.json')]
                assert protocol['model_requests_enabled'] is False
                assert len(cached)==4 and all(g.get('new_model_requests')==0 for g in cached)
                assert row['resource_readings']==4 and row['all_recorded_resources_match']
                row['cache_only_replay_verified']=True
            trials.append(row)
        for file in sorted(root.rglob('*generation.json')):
            r = json.loads(file.read_text())
            reused = bool(r.get('reused_generation'))
            calls.append(dict(source=str(file), panel=root.name, phase=r.get('phase'),
                              reused=reused, new_model_requests=0 if reused else 1,
                              prompt_tokens=r.get('prompt_tokens') if r.get('phase') == 'complete' else None,
                              completion_tokens=r.get('completion_tokens') if r.get('phase') == 'complete' else None,
                              valid_action=r.get('valid_action'),
                              command_envelope=r.get('command_envelope'),
                              finish_reason=r.get('finish_reason')))
    native = [c for c in calls if not c['reused']]
    result = dict(at=datetime.now(timezone.utc).isoformat(), trials=trials, generations=calls,
                  inference_accounting=dict(
                      submitted_model_requests=len(native),
                      phases=dict(Counter(c['phase'] for c in native)),
                      reused_response_records=len(calls)-len(native),
                      known_prompt_tokens=sum(c['prompt_tokens'] or 0 for c in native),
                      known_completion_tokens=sum(c['completion_tokens'] or 0 for c in native),
                      requests_with_unknown_final_usage=sum(c['completion_tokens'] is None for c in native),
                      cost_scope='Token lower bounds include retained implementation attempts; no GPU-time inference.'),
                  interpretation=[
                      'Public exit status or output schema alone is not task success.',
                      'Only rows with explicit official rewards have benchmark-graded outcomes.',
                      'Cached-command replay is not a new independent sample.',
                      'Single diagnostic continuations do not identify expected Q or population policy gains.',
                      'SQLite grading occurred only after every branch stopped model generation.',
                  ])
    temporary = OUT.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    temporary.replace(OUT)
    print(json.dumps(dict(at=result['at'], trials=len(trials), inference=result['inference_accounting']), ensure_ascii=False))
    for row in trials:
        print(row['panel'], row['task'], row['phase'], 'cleaned', row['cleanup_complete'],
              'official', row['official_verifier_rewards'])


if __name__ == '__main__':
    main()
