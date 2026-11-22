"""Executable probes derived from public task instructions and original inputs.

No benchmark verifier is imported. These are partial public checks, not an
assertion that their scores equal the official task reward.
"""
import json
from pathlib import Path


def merge_reference(data_root):
    import pandas as pd
    root = Path(data_root)
    readers = [pd.read_json, pd.read_csv, pd.read_parquet]
    names = ['source_a', 'source_b', 'source_c']
    files = ['users.json', 'users.csv', 'users.parquet']
    aliases = dict(id='user_id', userId='user_id', full_name='name', userName='name',
                   email_address='email', registration_date='created_date',
                   created_at='created_date', joined='created_date')
    sources = []
    for name, filename, reader in zip(names, files, readers):
        frame = reader(root / name / filename).rename(columns=aliases)
        sources.append({int(r['user_id']): r for r in frame.to_dict('records')})
    merged, conflicts = [], []
    for identifier in sorted(set().union(*(set(s) for s in sources))):
        rows = [(name, src[identifier]) for name, src in zip(names, sources) if identifier in src]
        merged.append({k: rows[0][1][k] for k in ['user_id', 'name', 'email', 'created_date']})
        for field in ['name', 'email', 'created_date']:
            values = {name: row[field] for name, row in rows}
            if len(set(values.values())) > 1:
                conflicts.append(dict(user_id=identifier, field=field, values=values,
                                      selected=next(iter(values.values()))))
    return merged, conflicts


def merger(data_root='/tmp/round126-original/data', output_root='/app'):
    import pandas as pd
    expected, conflicts = merge_reference(data_root)
    root = Path(output_root)
    checks = dict(merged_file=False, rows_and_priority=False, types_and_dates=False,
                  conflict_file=False, conflict_semantics=False)
    details = {}
    if (root / 'merged_users.parquet').exists():
        frame = pd.read_parquet(root / 'merged_users.parquet')
        fields = ['user_id', 'name', 'email', 'created_date']
        checks['merged_file'] = all(k in frame for k in fields)
        if checks['merged_file']:
            actual = frame[fields].sort_values('user_id').to_dict('records')
            checks['rows_and_priority'] = actual == expected
            checks['types_and_dates'] = (pd.api.types.is_integer_dtype(frame.user_id)
                and all(isinstance(r[k], str) for r in actual for k in fields[1:])
                and all(pd.Timestamp(r['created_date']).strftime('%Y-%m-%d') == r['created_date'] for r in actual))
            if actual != expected:
                details['row_mismatch'] = dict(actual=actual, expected=expected)
    if (root / 'conflicts.json').exists():
        report = json.loads((root / 'conflicts.json').read_text())
        checks['conflict_file'] = isinstance(report, dict) and isinstance(report.get('conflicts'), list)
        if checks['conflict_file']:
            key = lambda r: (r['user_id'], r['field'])
            actual = report['conflicts']
            checks['conflict_semantics'] = (report.get('total_conflicts') == len(actual) == len(conflicts)
                and sorted(actual, key=key) == sorted(conflicts, key=key))
            if not checks['conflict_semantics']:
                details['conflict_mismatch'] = dict(actual=report, expected=conflicts)
    return checks, details


def pytorch(root='/app', originals='/tmp/round126-original'):
    import torch
    torch.set_num_threads(1)
    root, originals = Path(root), Path(originals)
    checks = dict(torchscript=False, original_weights_unchanged=False,
                  state_compatible=False, only_output_changed=False, mse_improved=False)
    details = {}
    checks['original_weights_unchanged'] = (root / 'weights.pt').read_bytes() == (originals / 'weights.pt').read_bytes()
    if not (root / 'model.pt').exists():
        return checks, details
    model = torch.jit.load(str(root / 'model.pt'), map_location='cpu').eval()
    checks['torchscript'] = True
    original = torch.load(originals / 'weights.pt', map_location='cpu', weights_only=True)
    current = model.state_dict()
    checks['state_compatible'] = (set(current) == set(original)
        and all(current[k].shape == original[k].shape for k in original))
    if not checks['state_compatible']:
        return checks, details
    changed = [k for k in original if not torch.equal(original[k], current[k])]
    checks['only_output_changed'] = bool(changed) and all(k in ('output_layer.weight', 'output_layer.bias') for k in changed)
    details['changed_parameters'] = changed
    dataset = torch.load(originals / 'dataset.pt', map_location='cpu', weights_only=True)
    src, target = dataset['src_sequences'], dataset['tgt_sequences']
    required = [a for a in model.forward.schema.arguments if a.name != 'self' and not a.has_default_value()]
    args = (src,) if len(required) == 1 else (src, src)
    with torch.inference_mode():
        updated_loss = float(torch.mean((model(*args) - target) ** 2))
        model.load_state_dict(original)
        original_loss = float(torch.mean((model(*args) - target) ** 2))
    checks['mse_improved'] = updated_loss < original_loss
    details.update(updated_mse=updated_loss, original_mse=original_loss,
        evaluation='src is the prediction input; two-required-input models also receive src as decoder input. Target is used only for loss.')
    return checks, details


def portfolio(root='/app', originals='/tmp/round126-original'):
    import importlib.util
    import time
    import numpy as np
    root, originals = Path(root), Path(originals)
    checks = dict(correctness_5000=False, speed_5000=False, correctness_and_capacity_8000=False)
    # The task requires matching the original baseline, not an extra prohibition
    # on editing its file. Reference calculations always use the preserved copy.
    details = dict(baseline_modified=(root / 'portfolio_baseline.py').read_bytes() != (originals / 'portfolio_baseline.py').read_bytes())
    spec = importlib.util.spec_from_file_location('round126_frozen_baseline', originals / 'portfolio_baseline.py')
    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)
    spec = importlib.util.spec_from_file_location('round126_candidate', root / 'portfolio_optimized.py')
    candidate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(candidate)
    weights, covariance, returns = baseline.generate_test_data(5000)
    def timed(function, *args):
        started = time.perf_counter()
        value = function(*args)
        return time.perf_counter() - started, value
    base_time, base_risk = min(timed(baseline.portfolio_risk_python, weights, covariance) for _ in range(3))
    candidate_times = [timed(candidate.portfolio_risk_c, weights, covariance) for _ in range(3)]
    candidate_time, candidate_risk = min(candidate_times)
    candidate_return = candidate.portfolio_return_c(weights, returns)
    checks['correctness_5000'] = (abs(candidate_risk - base_risk) <= 1e-10
        and abs(candidate_return - baseline.portfolio_return_python(weights, returns)) <= 1e-10)
    checks['speed_5000'] = checks['correctness_5000'] and base_time >= 1.2 * candidate_time
    details.update(base_seconds=base_time, candidate_seconds=candidate_time,
                   speedup=base_time / max(candidate_time, 1e-12))
    del covariance, weights, returns
    # A dense 8000-square matrix, with an independent closed-form reference.
    n = 8000
    weights = np.full(n, 1 / n)
    covariance = np.full((n, n), .0001)
    np.fill_diagonal(covariance, .02)
    returns = np.linspace(.01, .09, n)
    expected_risk = (.0001 + (.02 - .0001) / n) ** .5
    checks['correctness_and_capacity_8000'] = (abs(candidate.portfolio_risk_c(weights, covariance) - expected_risk) <= 1e-10
        and abs(candidate.portfolio_return_c(weights, returns) - .05) <= 1e-10)
    return checks, details


PROBES = {'multi-source-data-merger': merger, 'pytorch-model-recovery': pytorch,
          'portfolio-optimization': portfolio}


def evaluate(task):
    checks = {}
    try:
        checks, details = PROBES[task]()
        checks = {name: bool(passed) for name, passed in checks.items()}
        return dict(checks=checks, details=details, score=sum(checks.values()) / len(checks))
    except Exception as error:
        # An unfinished or broken candidate is expected at an intermediate state.
        return dict(checks=checks, score=0., error=type(error).__name__ + ': ' + str(error)[-800:])


if __name__ == '__main__':
    import sys
    print('ROUND126_PUBLIC_PROBE=' + json.dumps(evaluate(sys.argv[1]), ensure_ascii=False))
