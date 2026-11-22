import importlib
from power_agent.skills_mild_recovery_round435 import install, CANDIDATE


def fresh_sampling():
    from power_agent import progress_sampling_round355 as sampling
    sampling = importlib.reload(sampling)
    for marker in ['_main_components404_installed', '_mild_recovery435_installed']:
        if hasattr(sampling, marker):
            delattr(sampling, marker)
    install(sampling)
    return sampling


def test_recovery_is_bounded_and_actions_keep_original_base():
    sampling = fresh_sampling()
    controller = sampling.ProgressController(CANDIDATE)
    assert controller.parameters(True)[0]['temperature'] == .6
    for index in range(6):
        controller.observe(True, [f'command{index}'], 'runtime failed')
        thought, stage = controller.parameters(True)
        action, _ = controller.parameters(False)
        assert stage == 'recovery_thought'
        assert .6 < thought['temperature'] <= 1.
        assert 0 < thought['presence_penalty'] <= .5
        assert action == dict(temperature=.6, presence_penalty=0., top_p=.95, top_k=20)
    controller.observe(False, ['success1'], 'ok')
    controller.observe(False, ['success2'], 'ok')
    assert controller.parameters(True)[0] == dict(temperature=.6, presence_penalty=0., top_p=.95, top_k=20)


def test_existing_main_retains_original_recovery_parameters():
    sampling = fresh_sampling()
    controller = sampling.ProgressController('skills_adapt_main428')
    controller.observe(True, ['command'], 'runtime failed')
    params, _ = controller.parameters(True)
    assert params['temperature'] == 1.0875
    assert params['presence_penalty'] == .7625
