import importlib.util
from pathlib import Path

from power_agent.main_experiment_components_round404 import install


def module():
    spec=importlib.util.spec_from_file_location('unmodified_progress404',
        Path(__file__).resolve().parents[1]/'power_agent/progress_sampling_round355.py')
    result=importlib.util.module_from_spec(spec)
    import sys
    sys.modules[spec.name]=result
    spec.loader.exec_module(result)
    install(result)
    return result


def test_no_loop_preserves_adaptive_and_error_recovery():
    m=module()
    a=m.ProgressController('main_tb404');b=m.ProgressController('ablate_tb_no_loop404')
    for c in [a,b]:c.observe(True,['run\n'],'RuntimeError: broken')
    assert a.parameters(True)==b.parameters(True)
    assert b.recipe.adaptive is True
    a=m.ProgressController('main_tb404');b=m.ProgressController('ablate_tb_no_loop404')
    for _ in range(2):
        for c in [a,b]:c.observe(False,['ls\n'],'unchanged')
    assert a.remaining>0 and b.remaining==0


def test_sampling_channel_ablations_preserve_trigger_and_other_channel():
    m=module()
    for bench in ['tb','skills','claw']:
        controllers=[m.ProgressController(p) for p in [f'main_{bench}404',
            f'ablate_{bench}_temperature_only404',f'ablate_{bench}_presence_only404']]
        for _ in range(3):
            states=[c.observe(True,['execute\n'],'RuntimeError: repeated') for c in controllers]
            assert states[0]==states[1]==states[2]
            for thinking in [True,False]:
                primary,temp,pres=[c.parameters(thinking)[0] for c in controllers]
                assert temp['temperature']==primary['temperature']
                assert pres['presence_penalty']==primary['presence_penalty']
                assert temp['presence_penalty']==.5
                assert pres['temperature']==1.
                assert temp['top_k']==pres['top_k']==primary['top_k']
                assert temp['top_p']==pres['top_p']==primary['top_p']


def test_disable_errors_preserves_loop_recovery():
    m=module();c=m.ProgressController('ablate_skills_no_error_trigger404')
    c.observe(True,['first\n'],'RuntimeError: first')
    assert c.remaining==0
    for _ in range(2):c.observe(False,['same\n'],'unchanged')
    assert c.remaining>0 and c.recipe.adaptive is True


def test_main_profiles_match_declared_benchmark_configuration():
    m=module()
    assert m.RECIPES['main_tb404'].feedback_mode=='typed'
    assert m.RECIPES['main_skills404'].feedback_mode=='expanded'
    assert m.RECIPES['main_claw404'].feedback_mode=='expanded'
    assert m.RECIPES['ablate_claw_no_adaptive404'].loops is True
    assert m.RECIPES['ablate_claw_no_adaptive404'].errors is True
