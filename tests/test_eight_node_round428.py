import importlib.util
import json
from pathlib import Path
import sys

from power_agent.skills_adaptation_round428 import install
from power_agent import experiment_priority_round428 as priority


def sampling():
    spec = importlib.util.spec_from_file_location('_sampling428_test',
        Path(__file__).parents[1] / 'power_agent/progress_sampling_round355.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    install(module)
    return module


def test_matched_static_anchor_does_not_recover_after_errors_or_repetition():
    module = sampling()
    main = module.ProgressController('skills_adapt_main428')
    static = module.ProgressController('skills_adapt_static_anchor428')
    for _ in range(3):
        for controller in [main, static]:
            controller.observe(True, ['same action'], 'Traceback: RuntimeError: failed')
    assert main.remaining > 0 and static.remaining == 0
    for thinking in [False, True]:
        params, _ = static.parameters(thinking)
        assert (params['temperature'], params['presence_penalty']) == (.6, 0.)


def test_channel_ablations_keep_same_recovery_timing_and_other_channel():
    module = sampling()
    controllers = [module.ProgressController(name) for name in [
        'skills_adapt_main428', 'skills_adapt_temperature_only428', 'skills_adapt_presence_only428']]
    for _ in range(3):
        states = [c.observe(True, ['run'], 'RuntimeError: broken') for c in controllers]
        assert states[0] == states[1] == states[2]
        for thinking in [True, False]:
            main, temperature, presence = [c.parameters(thinking)[0] for c in controllers]
            assert temperature['temperature'] == main['temperature']
            assert temperature['presence_penalty'] == 0.
            assert presence['temperature'] == .6
            assert presence['presence_penalty'] == main['presence_penalty']


def test_global_seed_gate_uses_coverage_not_scores(tmp_path, monkeypatch):
    control = tmp_path / 'control.json'
    monkeypatch.setattr(priority, 'CONTROL', control)
    control.write_text(json.dumps(dict(core_complete=False, main_score=1.)))
    assert not priority.seed_admitted()
    control.write_text(json.dumps(dict(core_complete=True, main_score=0.)))
    assert priority.seed_admitted()
