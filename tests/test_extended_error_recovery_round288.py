from power_agent.extended_error_recovery_round288 import RecoverySchedule


def test_saved_compiler_error_and_bounded_recovery():
    signal=RecoverySchedule(3)
    mode=signal.update('New Terminal Output:\nimage.c:27:17: error: undeclared identifier\n')
    assert mode['extended_error'] and not mode['original_error'] and mode['recovery']
    assert signal.update('New Terminal Output:\nchecking header\n')['recovery']
    assert signal.update('New Terminal Output:\nheader found\n')['recovery']
    assert not signal.update('New Terminal Output:\ncompile succeeded\n')['recovery']


def test_saved_fail_colon_and_original_typeerror():
    signal=RecoverySchedule(1)
    mode=signal.update('New Terminal Output:\nFAIL: List not found\n')
    assert mode['extended_error'] and mode['recovery']
    assert not signal.update('New Terminal Output:\nlist created\n')['recovery']
    mode=signal.update('New Terminal Output:\nTypeError: unsupported operand\n')
    assert mode['original_error'] and mode['recovery']


def test_repeated_terminal_pane_does_not_refresh_recovery():
    signal=RecoverySchedule(1)
    screen='Current Terminal Screen:\nfile.cpp:3: error: missing declaration\nNew Terminal Output:\n'
    assert signal.update(screen)['recovery']
    assert not signal.update(screen)['recovery']
