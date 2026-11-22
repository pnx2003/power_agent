import pytest

from scripts.sampling_confirmation_round171 import choose_candidate, paired_summary, invariant_candidate, adverse_paired_summary


def screen(scores):
    tasks = ['a', 'b', 'c', 'd']
    return tasks, dict(complete=True, records=[dict(task=t, arm=arm, valid=True, reward=int(i<count))
        for arm,count in scores.items() for i,t in enumerate(tasks)])


def test_partial_screen_cannot_promote_a_positive_example():
    tasks, analysis = screen(dict(native_stats=0,code_recipe=4,general_recipe=4,feedback_recipe=4))
    analysis['complete'] = False
    assert choose_candidate(analysis,tasks) is None


def test_full_scope_ties_follow_registered_order_and_feedback_requires_coding_gain():
    tasks, analysis = screen(dict(native_stats=1,code_recipe=3,general_recipe=3,feedback_recipe=3))
    assert choose_candidate(analysis,tasks) == 'code_recipe'
    tasks, analysis = screen(dict(native_stats=1,code_recipe=2,general_recipe=2,feedback_recipe=3))
    assert choose_candidate(analysis,tasks) == 'feedback_recipe'
    analysis['records'].pop()
    with pytest.raises(ValueError,match='entire registered task set'):
        choose_candidate(analysis,tasks)


def test_paired_evidence_uses_same_task_and_reports_endpoint_direction():
    records = []
    for i in range(8):
        for arm,reward in [('candidate',1),('native_stats',0)]:
            records.append(dict(task=str(i),arm=arm,reward=reward,valid=True,endpoint='local' if i%2 else 'remote'))
    records.append(dict(task='unmatched',arm='candidate',reward=1,valid=True,endpoint='local'))
    summary = paired_summary(records,'candidate','native_stats',final=True)
    assert summary['pairs'] == 8 and summary['wins'] == 8 and summary['losses'] == 0
    assert summary['exact_pvalue'] == 2/256
    assert summary['task_bootstrap_95'] == [1.,1.]
    assert all(x['net_successes'] == 4 for x in summary['by_endpoint'].values())


def test_missing_labels_choose_only_the_winner_shared_by_every_completion():
    import copy
    import itertools
    tasks, analysis = screen(dict(native_stats=1,code_recipe=3,general_recipe=2,feedback_recipe=2))
    missing = [i for i,r in enumerate(analysis['records']) if r['task'] == 'd' and r['arm'] in ['native_stats','code_recipe']]
    for i in missing:
        analysis['records'][i].update(valid=False,reward=None)
    analysis['complete'] = False
    decision = invariant_candidate(analysis,tasks)
    assert decision['candidate'] == 'code_recipe'
    for values in itertools.product([0,1],repeat=len(missing)):
        complete = copy.deepcopy(analysis)
        complete['complete'] = True
        for i,value in zip(missing,values):
            complete['records'][i].update(valid=True,reward=value)
        assert choose_candidate(complete,tasks) == decision['candidate']


def test_missing_labels_that_can_change_the_winner_block_promotion():
    tasks, analysis = screen(dict(native_stats=1,code_recipe=2,general_recipe=3,feedback_recipe=0))
    row = next(r for r in analysis['records'] if r['arm']=='code_recipe' and r['task']=='c')
    row.update(valid=False,reward=None)
    decision = invariant_candidate(analysis,tasks)
    assert decision['candidate'] is None and decision['status']=='unresolved_missing_scores'


def test_adverse_confirmation_bound_preserves_unknowns_and_covers_every_completion():
    import copy
    import itertools
    records = [dict(task=str(i),arm=arm,reward=reward,valid=True,endpoint='local' if i%2 else 'remote')
               for i in range(8) for arm,reward in [('candidate',1),('native_stats',0)]]
    records += [dict(task='unknown',arm=arm,reward=None,valid=False,endpoint='local')
                for arm in ['candidate','native_stats']]
    worst = adverse_paired_summary(records,'candidate','native_stats',final=True)
    assert worst['pairs']==9 and worst['wins']==8 and worst['losses']==1
    assert worst['exact_pvalue']==20/512
    assert records[-1]['reward'] is None and records[-2]['reward'] is None
    for values in itertools.product([0,1],repeat=2):
        actual = copy.deepcopy(records)
        for row,value in zip(actual[-2:],values):
            row.update(reward=value,valid=True)
        summary = paired_summary(actual,'candidate','native_stats',final=True)
        assert summary['difference'] >= worst['difference']
        assert summary['exact_pvalue'] <= worst['exact_pvalue']
        assert summary['task_bootstrap_95'][0] >= worst['task_bootstrap_95'][0]
