import json
from pathlib import Path
import shutil

import pandas as pd
import pytest
import torch

from power_agent.execution_probes_round126 import PROBES, evaluate, merge_reference, merger, pytorch
from power_agent.execution_resampling import resampling_probabilities, sequence_power_probabilities


PUBLIC_DATA = Path('/cpfs01/pnx/terminal-bench-2-1/tasks/multi-source-data-merger/environment/data')


def test_public_merge_check_distinguishes_wrong_priority_from_correct_format(tmp_path):
    rows, conflicts = merge_reference(PUBLIC_DATA)
    frame = pd.DataFrame(rows)
    frame.to_parquet(tmp_path / 'merged_users.parquet')
    (tmp_path / 'conflicts.json').write_text(json.dumps(dict(total_conflicts=len(conflicts), conflicts=conflicts)))
    checks, _ = merger(PUBLIC_DATA, tmp_path)
    assert all(checks.values())
    frame.loc[frame.user_id == 101, 'email'] = 'john@c.com'
    frame.to_parquet(tmp_path / 'merged_users.parquet')
    checks, details = merger(PUBLIC_DATA, tmp_path)
    assert checks['merged_file'] and checks['types_and_dates']
    assert not checks['rows_and_priority']
    assert details['row_mismatch']['expected'][0]['email'] == 'john@a.com'


def test_public_merge_check_rejects_an_incorrect_conflict_selection(tmp_path):
    rows, conflicts = merge_reference(PUBLIC_DATA)
    pd.DataFrame(rows).to_parquet(tmp_path / 'merged_users.parquet')
    conflicts[0]['selected'] = 'wrong source value'
    (tmp_path / 'conflicts.json').write_text(json.dumps(dict(total_conflicts=len(conflicts), conflicts=conflicts)))
    checks, _ = merger(PUBLIC_DATA, tmp_path)
    assert checks['conflict_file']
    assert not checks['conflict_semantics']


class TinyRecovered(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = torch.nn.Linear(4, 4)
        self.output_layer = torch.nn.Linear(4, 4)

    def forward(self, x):
        return self.output_layer(self.hidden(x))


def test_pytorch_check_requires_improvement_and_frozen_other_layers(tmp_path):
    originals = tmp_path / 'original'
    root = tmp_path / 'app'
    originals.mkdir()
    root.mkdir()
    torch.manual_seed(126)
    model = TinyRecovered().eval()
    torch.save(model.state_dict(), originals / 'weights.pt')
    torch.save(dict(src_sequences=torch.ones(2, 3, 4), tgt_sequences=torch.zeros(2, 3, 4)), originals / 'dataset.pt')
    shutil.copyfile(originals / 'weights.pt', root / 'weights.pt')
    with torch.no_grad():
        model.output_layer.weight.zero_()
        model.output_layer.bias.zero_()
    torch.jit.script(model).save(str(root / 'model.pt'))
    checks, _ = pytorch(root, originals)
    assert all(checks.values())
    with torch.no_grad():
        model.hidden.weight.add_(1.)
    torch.jit.script(model).save(str(root / 'model.pt'))
    checks, _ = pytorch(root, originals)
    assert checks['mse_improved']
    assert not checks['only_output_changed']


def test_resampling_uses_exponential_score_differences_and_preserves_ties():
    assert resampling_probabilities([0., 0.]) == [.5, .5]
    low, high = resampling_probabilities([0., 1.])
    assert high / low == pytest.approx(__import__('math').exp(4))
    assert resampling_probabilities([1000., 1001.]) == pytest.approx([low, high])


def test_numpy_numeric_comparisons_remain_serializable(monkeypatch):
    import numpy as np
    monkeypatch.setitem(PROBES, 'numpy_comparison', lambda: ({'correct': np.bool_(True)}, {}))
    result = evaluate('numpy_comparison')
    assert json.loads(json.dumps(result))['checks']['correct'] is True


def test_sequence_power_uses_the_proposal_density_correction():
    import math
    log_probabilities = [math.log(.2), math.log(.8)]
    assert sequence_power_probabilities(log_probabilities, alpha=1.) == [.5, .5]
    assert sequence_power_probabilities(log_probabilities, alpha=2.) == pytest.approx([.2, .8])
