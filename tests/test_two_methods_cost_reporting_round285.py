import importlib.util
from pathlib import Path


spec=importlib.util.spec_from_file_location('report285',Path(__file__).resolve().parents[1]/'scripts/validate_two_sampling_methods_round285.py')
report=importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


def row(task,arm,inputs,outputs,*,valid=True,complete=True,seconds=10):
    return dict(task=task,arm=arm,valid=valid,billing=complete,seconds=seconds,
        physical_RPC=dict(requests=2,responses=2 if complete else 1,
            valid_output_responses=2 if complete else 1,
            known_input_tokens=inputs,known_output_tokens=outputs))


def test_same_tasks_include_development_and_do_not_count_unmatched_work():
    records=[row('development','method',20,10),row('development','native_stats',10,20),
             row('new','method',40,30),row('new','native_stats',20,40),
             row('not_finished','method',1000,1000,valid=False),
             row('not_finished','native_stats',1000,1000),
             row('only_method','method',1000,1000)]
    result=report.cost_comparison(records,'method','native_stats')
    pairs=result['same_scored_task_pairs']
    assert pairs['tasks']==['development','new']
    assert pairs['candidate']['known_input_tokens']==60
    assert pairs['native']['known_input_tokens']==30
    assert pairs['candidate_over_native_ratios']['input_tokens']==2


def test_missing_final_usage_is_retained_and_excluded_from_exact_ratio_subset():
    records=[row('complete','method',20,10),row('complete','native_stats',10,20),
             row('missing_usage','method',30,40,complete=False),
             row('missing_usage','native_stats',50,60)]
    result=report.cost_comparison(records,'method','native_stats')
    all_pairs=result['same_scored_task_pairs']
    exact=result['fully_accounted_same_task_pairs']
    assert all_pairs['pairs']==2 and all_pairs['candidate']['unknown_final_usage_requests']==1
    assert all_pairs['candidate']['complete_accounting'] is False
    assert exact['pairs']==1 and exact['tasks']==['complete']
    assert exact['candidate_over_native_ratios']['output_tokens']==.5


def test_duration_does_not_treat_missing_seconds_as_zero(tmp_path):
    path=tmp_path/'outcome.json'
    path.write_text('{"actor_metadata": "'+('x'*10000)+'", "seconds": 12.5}\n')
    assert report.elapsed_seconds(path)==12.5
    records=[row('a','method',1,1,seconds=20),row('a','native_stats',1,1,seconds=10),
             row('b','method',1,1,seconds=None),row('b','native_stats',1,1,seconds=100)]
    result=report.cost_comparison(records,'method','native_stats')['same_scored_task_pairs']
    assert result['pairs']==2 and result['timing']['pairs']==1
    assert result['candidate_over_native_ratios']['trial_elapsed_seconds']==2
