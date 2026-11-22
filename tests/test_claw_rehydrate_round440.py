from dataclasses import asdict
from power_agent.clawarena_progress_round371 import ClawProgress
from power_agent.progress_sampling_round355 import Recipe
from power_agent.claw_rehydrate_round440 import install


def test_rehydration_matches_incremental_public_feedback_without_verifier_data():
    profile = asdict(Recipe(loops=True, adaptive=True, window=2, action_mode='base'))
    history = [dict(role='system', content='system'), dict(role='user', content='task')]
    incremental = ClawProgress(profile, error_detector=lambda messages: True)
    for index in range(3):
        history.extend([
            dict(role='assistant', content='', tool_calls=[dict(id=str(index),
                function=dict(name='execute', arguments='{"command":"same"}'))]),
            dict(role='tool', tool_call_id=str(index), content='same error')])
        expected = incremental.plan(history)
    replacement = ClawProgress(profile, error_detector=lambda messages: True)
    install(replacement)
    actual = replacement.plan(history)
    assert actual['state'] == expected['state']
    assert actual['thought_parameters'] == expected['thought_parameters']
    assert actual['action_parameters'] == expected['action_parameters']
    assert replacement.plan(history)['state'] == actual['state']
