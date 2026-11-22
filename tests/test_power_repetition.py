from dataclasses import replace

import pytest

from power_agent.power_repetition import (
    RepetitionStep,
    logged_repetition_steps,
    repetition_adjustment,
    repetition_matches,
    repetition_matches_v2,
)


def step(sample_id, command='python3 inspect_api.py', output='AttributeError: missing method'):
    return RepetitionStep(sample_id, (command,), output, '/app', '/app', True, True)


def test_repeated_queries_and_short_cycles_have_no_cross_branch_memory():
    a, b = step(1), step(2, 'cat README.md', 'usage')
    prefix = [a, b]
    repeated = repetition_matches(prefix + [replace(a, sample_id=3), replace(b, sample_id=4)])
    assert repeated == [
        {'sample_id': 3, 'previous_sample_id': 1, 'period': 2},
        {'sample_id': 4, 'previous_sample_id': 2, 'period': 2},
    ]
    assert repetition_matches(prefix + [step(5, output='new API information')]) == []
    assert repetition_matches(prefix) == []
    assert len(repetition_matches([replace(a, sample_id=i) for i in range(5)])) == 4


@pytest.mark.parametrize('changes', [
    {'commands': ('',)}, {'commands': ('sleep 5',)}, {'commands': ('tail -20 build.log',)},
    {'idle_before': False}, {'idle_after': False}, {'timed_out': True}, {'complete': True},
    {'cwd_after': '/other'},
])
def test_waits_busy_work_and_completion_are_not_penalized(changes):
    first = replace(step(1), **changes)
    assert repetition_matches([first, replace(first, sample_id=2)]) == []


def test_edits_break_repeat_detection_before_recompilation():
    compile_step = step(1, 'make', 'compile failed')
    edit = step(2, "sed -i 's/old/new/' main.c", 'changed')
    assert repetition_matches([compile_step, edit, replace(compile_step, sample_id=3)]) == []
    write = step(4, "cat > main.c <<'EOF'\ncode\nEOF", 'code')
    assert repetition_matches([write, replace(write, sample_id=5)]) == []


def test_new_results_are_not_erased_by_output_normalization():
    first = step(1, 'make test', '366 passed in 0.59s')
    changed = replace(first, sample_id=2, output='366 passed in 0.60s')
    assert repetition_matches([first, changed]) == []
    wrapped = replace(first, sample_id=3,
                      output='New Terminal Output:\nroot@another:/app# make test\n'
                             '\x1b[32m366 passed in 0.59s\x1b[0m\nroot@another:/app#\n')
    assert repetition_matches([first, wrapped])[0]['sample_id'] == 3


def test_logged_steps_use_checkpoint_state_and_match_runtime_detector():
    samples = {i: {'response': '{"commands": [{"keystrokes": "cat README.md"}]}',
                   'terminal_output': 'usage'} for i in [1, 2, 3]}
    checkpoints = {i: {'event': 'checkpoint_saved', 'cwd': '/app'} for i in samples}
    steps = logged_repetition_steps([1, 2, 3], samples, checkpoints, '/app')
    assert [m['sample_id'] for m in repetition_matches(steps)] == [2, 3]
    checkpoints[2] = {'event': 'checkpoint_deferred'}
    assert repetition_matches(logged_repetition_steps([1, 2, 3], samples, checkpoints, '/app')) == []


@pytest.mark.parametrize('penalty', [-1, float('nan'), float('inf')])
def test_penalty_rejects_invalid_configuration(penalty):
    with pytest.raises(ValueError, match='finite and nonnegative'):
        repetition_adjustment(penalty, 1, 0)


def test_progress_detector_finds_persistent_errors_despite_different_edits():
    steps = [step(i, f"sed -i 's/old/new{i}/' main.py; python main.py", 'AttributeError: missing method')
             for i in range(1, 4)]
    assert repetition_matches(steps) == []
    assert repetition_matches_v2(steps) == [dict(
        sample_id=3, previous_sample_id=2, period=1, reason='persistent_error')]
    steps[-1] = replace(steps[-1], output='Tests passed')
    assert repetition_matches_v2(steps) == []


def test_progress_detector_ignores_timing_noise_but_preserves_answer_values():
    assert repetition_matches_v2([step(1, output='366 passed in 0.59s'),
                                  step(2, output='366 passed in 0.60s')])
    assert not repetition_matches_v2([step(1, output='answer=42'), step(2, output='answer=43')])


def test_progress_detector_allows_busy_waits_and_normal_completion_confirmation():
    busy = [replace(step(i, '', 'building'), idle_after=False) for i in range(4)]
    assert repetition_matches_v2(busy) == []
    done = [replace(step(i, '', 'done'), complete=True) for i in range(3)]
    assert repetition_matches_v2(done[:2]) == []
    assert repetition_matches_v2(done)[0]['reason'] == 'repeated_completion'
