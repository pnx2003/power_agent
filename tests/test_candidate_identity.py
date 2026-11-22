from types import SimpleNamespace

from power_agent.artifact_mcmc_power import ArtifactCheckpoint
from power_agent.candidate_identity import (
    candidate_fingerprint, implementation_commands, strategy_branch_point,
)
from tests.test_cumulative_mcmc_power import turn


def command_turn(sample_id, command):
    item = turn(sample_id)
    item.commands = [SimpleNamespace(keystrokes=command)]
    return item


def test_fingerprint_ignores_setup_checks_and_completion_chatter():
    first = [
        command_turn(1, 'pip install numpy'),
        command_turn(2, "cat > /app/solve.py <<'PY'\nprint('one')\nPY"),
        command_turn(3, 'pytest -q'),
    ]
    second = [
        command_turn(4, 'pip install numpy'),
        command_turn(5, "cat > /app/solve.py <<'PY'\nprint('one')\nPY"),
        command_turn(6, 'python -m pytest -q'),
    ]
    assert candidate_fingerprint(first) == candidate_fingerprint(second)
    assert implementation_commands(first) == implementation_commands(second)


def test_fingerprint_distinguishes_materially_different_artifacts():
    first = [command_turn(1, "cat > /app/solve.py <<'PY'\nprint('one')\nPY")]
    second = [command_turn(2, "cat > /app/solve.py <<'PY'\nprint('two')\nPY")]
    assert candidate_fingerprint(first) != candidate_fingerprint(second)


def test_strategy_branch_preserves_setup_but_precedes_first_material_write():
    turns = [
        command_turn(1, 'pip install numpy'),
        command_turn(2, 'ls -la /app'),
        command_turn(3, "cat > /app/solve.py <<'PY'\nprint('one')\nPY"),
        command_turn(4, 'pytest -q'),
    ]
    checkpoints = [ArtifactCheckpoint(f'image-{i}', '/app', i) for i in range(5)]
    assert strategy_branch_point(turns, checkpoints) == 2


def test_strategy_branch_uses_latest_available_checkpoint_before_write():
    turns = [
        command_turn(1, 'pip install numpy'),
        command_turn(2, "cat > /app/solve.py <<'PY'\nprint('one')\nPY"),
    ]
    checkpoints = [ArtifactCheckpoint('root', '/app', 0),
                   ArtifactCheckpoint(None, '/app', 1),
                   ArtifactCheckpoint('done', '/app', 2)]
    assert strategy_branch_point(turns, checkpoints) == 0
