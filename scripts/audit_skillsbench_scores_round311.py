"""Keep official task rewards distinct from diagnostic unit-test pass fractions."""
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path('/cpfs01/pnx/power_agent')
D = ROOT / 'artifacts/skillsbench_official_round310_20261019'
OUT = ROOT / 'artifacts/skillsbench_adapter_audit_round311_20261019'


def audit():
    manifest = json.loads((D / 'manifest.json').read_text())
    rows = []
    for row in manifest['rows']:
        if not row.get('valid'):
            continue
        if row.get('official_artifacts'):
            artifacts = Path(row['official_artifacts'])
        else:
            artifacts = Path(row['attempts'][-1]['attempt_directory']) / 'artifacts'
        reward_path = next(artifacts.rglob('reward.txt'), None)
        ctrf_path = next(artifacts.rglob('ctrf.json'), None)
        summary = json.loads(ctrf_path.read_text())['results']['summary'] if ctrf_path else None
        tests = summary.get('tests', 0) if summary else 0
        fraction = summary['passed'] / tests if tests else None
        rows.append(dict(arm=row['arm'], task=row['task'], official_reward=row['reward'],
                         raw_reward=float(reward_path.read_text()) if reward_path else None,
                         test_summary=summary, test_pass_fraction=fraction,
                         reward_file=str(reward_path) if reward_path else None,
                         ctrf_file=str(ctrf_path) if ctrf_path else None))
    names = {arm: {r['task'] for r in rows if r['arm'] == arm} for arm in ('base', 'thought05')}
    paired = names['base'] & names['thought05']

    def summarize(selected):
        with_tests = [r for r in selected if r['test_pass_fraction'] is not None]
        return dict(tasks=len(selected), official_mean_reward=sum(r['official_reward'] for r in selected) / len(selected) if selected else None,
                    tasks_with_test_reports=len(with_tests),
                    macro_test_pass_fraction=sum(r['test_pass_fraction'] for r in with_tests) / len(with_tests) if with_tests else None,
                    passed_tests=sum(r['test_summary']['passed'] for r in with_tests),
                    reported_tests=sum(r['test_summary']['tests'] for r in with_tests))

    report = dict(at=datetime.now(timezone.utc).isoformat(),
                  interpretation='Official rewards follow each task verifier. Unit-test pass fractions are a separate diagnostic, can include environment checks, and are not substituted for official rewards.',
                  score_collection_mismatches=[r for r in rows if r['raw_reward'] is not None and r['official_reward'] != r['raw_reward']],
                  all_valid={arm:summarize([r for r in rows if r['arm']==arm]) for arm in names},
                  paired={arm:summarize([r for r in rows if r['arm']==arm and r['task'] in paired]) for arm in names},
                  rows=rows)
    OUT.mkdir(exist_ok=True)
    (OUT / 'score_audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k:v for k,v in report.items() if k!='rows'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    audit()
