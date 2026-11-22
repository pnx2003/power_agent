import json
from unittest.mock import patch

from scripts.expand_terminal_full_round350 import extend
from scripts.full_terminal_comparison_round350 import paired,report
from scripts import run_terminal_research_round335 as runner
from scripts import rolling_terminal_tuning_round347 as rolling


def test_extension_keeps_grades_configuration_and_base_pause():
    job=dict(id='method',benchmark='terminalbench',policy='method_explore_first',seed=111,
        policy_overrides={'length_boundary':512},tasks=['task88','task00'])
    base=dict(id='base',policy='fixed_base',tasks=['task00'])
    plan=dict(jobs=[job,base],terminal_priority_round345={'priority':['method']},deferred_base_jobs=['paused'])
    tasks=[f'task{i:02}' for i in range(89)]
    result=extend(plan,tasks);new=result['jobs'][0]
    assert len(new['tasks'])==89 and new['tasks'][:2]==job['tasks']
    assert new['id']==job['id'] and new['policy_overrides']==job['policy_overrides']
    assert result['jobs'][1]==base and result['deferred_base_jobs']==['paused']
    assert extend(result,tasks)==result
    assert plan['jobs'][0]['tasks']==['task88','task00']


def test_comparison_uses_intersection_and_keeps_zero():
    result=paired({'a':0,'b':1,'method_only':1},{'a':1,'b':0,'base_only':1})
    assert result['n']==2 and result['left_passed']==result['right_passed']==1
    assert result['wins']==result['losses']==1 and result['delta_pp']==0
    assert paired({'a':0},{'b':1})['left_rate'] is None


def test_finished_diagnostic_cache_does_not_skip_full_extension(tmp_path):
    (tmp_path/'terminal.json').write_text(json.dumps(dict(phase='finished',completed_units=24)))
    expected=dict(phase='finished',pending=[],completed_units=89)
    with patch.object(runner,'_run_job_body',return_value=expected) as body:
        result=runner.run_job(tmp_path,dict(tasks=list(range(89))),{}, {})
    body.assert_called_once()
    assert result['completed_units']==89


def test_rolling_reopens_24_task_completion_after_scope_extension(tmp_path):
    folder=tmp_path/'jobs'/'candidate';folder.mkdir(parents=True)
    (tmp_path/'plan.json').write_text(json.dumps(dict(jobs=[dict(id='candidate',tasks=list(range(89)))])))
    (folder/'terminal.json').write_text(json.dumps(dict(phase='finished',completed_units=24)))
    with patch.object(rolling,'R',tmp_path):
        assert not rolling.finished('candidate')
        (folder/'terminal.json').write_text(json.dumps(dict(phase='finished',completed_units=89)))
        assert rolling.finished('candidate')


def test_report_excludes_unknowns_and_distinguishes_all_from_started_intersection(tmp_path):
    jobs=[dict(id='a',policy='method',seed=111,tasks=['x','y']),
          dict(id='b',policy='method_other',seed=111,tasks=['x','y'])]
    (tmp_path/'plan.json').write_text(json.dumps(dict(jobs=jobs,terminal_priority_round345={'priority':['a','b']})))
    folder=tmp_path/'jobs'/'a';folder.mkdir(parents=True)
    (folder/'terminal_scores.json').write_text(json.dumps(dict(scores={'x':0,'y':None})))
    baseline=tmp_path/'base.json'
    baseline.write_text(json.dumps(dict(records=[dict(arm='native_stats',valid=True,task='x',reward=1),
        dict(arm='native_stats',valid=False,task='y',reward=None)])))
    result=report(tmp_path,baseline)
    assert result['versus_base']['a']['n']==1
    assert result['versus_base']['a']['left_passed']==0
    assert result['coverage']['a']['missing']==['y']
    assert result['started_candidates_common']['n']==1
    assert result['all_candidates_common']['n']==0
    assert result['coverage']['b']['valid']==0
