from dataclasses import asdict
import json
from unittest.mock import patch

from power_agent import clawarena_validation_round374 as validation
from power_agent.progress_sampling_round355 import RECIPES


def design():
    profiles=[dict(name='fixed_explore',scope='full',recipe=None),
              dict(name='fixed_t080_p050',scope='full',recipe=asdict(RECIPES['fixed_t080_p050'])),
              dict(name='action_presence0',scope='full',recipe=asdict(RECIPES['action_presence0']),source_snapshot='frozen'),
              dict(name='thought_t11_action0',scope='pilot',recipe=asdict(RECIPES['thought_t11_action0']))]
    cases=[dict(id=p['name']+'/'+s,profile=p['name'],scenario=s,phase='finished') for p in profiles for s in ['a','b']]
    cases[-1]['phase']='queued'  # Not part of this profile's declared1-scene pilot.
    plan=dict(profiles=profiles,cases=cases,pilot=['a'],all_tasks=['a','b'])
    report=dict(profiles=[dict(profile=p['name'],valid=2 if p['scope']=='full' else 1,
                   score=dict(sms=score)) for p,score in zip(profiles,[.4,.6,.7,.5])])
    return plan,report


def test_validation_waits_for_declared_screens_then_freezes_against_strongest_static(tmp_path):
    plan,report=design()
    pending=plan['cases'][-2];pending['phase']='running'
    with patch.object(validation,'observed_intervention',return_value=True):
        assert not validation.freeze_validation(plan,report,tmp_path,['http://one','http://two'])
        pending['phase']='finished'
        assert validation.freeze_validation(plan,report,tmp_path,['http://one','http://two'])
        assert not validation.freeze_validation(plan,report,tmp_path,['http://one','http://two'])
    selected=plan['validation_selection']
    assert selected['control_policy']=='fixed_t080_p050'
    assert selected['candidate_policy']=='action_presence0' and selected['validation_seed']==222
    new=plan['profiles'][-2:]
    assert all(p['seed']==222 and p['stage']=='validation' for p in new)
    assert new[-1]['source_snapshot']=='frozen'
    assert new[-1]['recipe']==asdict(RECIPES['action_presence0'])
    for sid in ['a','b']:
        cases=[c for c in plan['cases'] if c['scenario']==sid and c['profile'] in {p['name'] for p in new}]
        assert len(cases)==2 and cases[0]['endpoint']==cases[1]['endpoint']
        assert all(c['phase']=='queued' and not c['attempts'] for c in cases)


def test_small_gain_or_no_actual_intervention_does_not_start_validation(tmp_path):
    plan,report=design();report['profiles'][2]['score']['sms']=.61
    with patch.object(validation,'observed_intervention',return_value=True):
        assert not validation.freeze_validation(plan,report,tmp_path,['http://one'])
    plan,report=design()
    with patch.object(validation,'observed_intervention',return_value=False):
        assert not validation.freeze_validation(plan,report,tmp_path,['http://one'])
    assert 'validation_selection' not in plan


def test_static_anchor_difference_is_not_mistaken_for_a_feedback_intervention(tmp_path):
    profile=dict(name='cool_anchor_typed',recipe=asdict(RECIPES['cool_anchor_typed']))
    folder=tmp_path/'cases/cool/a/attempt1';folder.mkdir(parents=True)
    (folder.parent/'selected.json').write_text(json.dumps(dict(metadata_path=str(folder/'runs/run/a/metadata.json'))))
    journal=folder/'sampling_stages.jsonl'
    plan=dict(cases=[dict(id='cool/a',profile=profile['name'],phase='finished')])
    def write(temp):
        journal.write_text(json.dumps(dict(stages=[dict(returned_tokens=3,parameters=dict(
            temperature=temp,presence_penalty=.5,top_p=.95,top_k=20))]))+'\n')
    write(.8)
    assert not validation.observed_intervention(tmp_path,plan,profile)
    write(1.0875)
    assert validation.observed_intervention(tmp_path,plan,profile)


def test_validation_report_uses_fresh_seed_control_not_exploratory_control(tmp_path):
    from scripts import explore_clawarena_phases_round367 as experiment
    profiles=[dict(name='fixed_explore',scope='full'),
              dict(name='validate_control',scope='full',seed=222,stage='validation'),
              dict(name='validate_candidate',scope='full',seed=222,stage='validation')]
    cases=[]
    for p,passed in zip(profiles,[0,1,0]):
        folder=tmp_path/'cases'/p['name']/'a';folder.mkdir(parents=True)
        (folder/'selected.json').write_text(json.dumps(dict(scenario='a',passed=passed,rounds=1,mqs=.5)))
        cases.append(dict(id=p['name']+'/a',profile=p['name'],scenario='a'))
    plan=dict(profiles=profiles,cases=cases,validation_selection=dict(control_profile='validate_control'))
    with patch.object(experiment,'R',tmp_path):report=experiment.report(plan)
    row=report['profiles'][-1]
    assert row['seed']==222 and row['control']['passed']==1
    assert row['delta_sms']==-.5


def test_exploratory_comparison_does_not_mix_in_validation_cases(tmp_path):
    from scripts import analyze_exploration_controls_round370 as comparison
    profiles=[dict(name='fixed_explore'),dict(name='action_presence0'),dict(name='validate_candidate',seed=222)]
    cases=[]
    for p in profiles:
        folder=tmp_path/'cases'/p['name']/'a';folder.mkdir(parents=True)
        (folder/'selected.json').write_text(json.dumps(dict(passed=1,rounds=1,mqs=.5)))
        cases.append(dict(id=p['name']+'/a',profile=p['name'],scenario='a'))
    (tmp_path/'plan.json').write_text(json.dumps(dict(profiles=profiles,cases=cases)))
    # The exploratory reporter expects these predefined controls to exist.
    for name in ['split_fixed_control','fixed_t100_p025','fixed_t080_p050']:
        profiles.append(dict(name=name))
    (tmp_path/'plan.json').write_text(json.dumps(dict(profiles=profiles,cases=cases)))
    with patch.object(comparison,'CLAW',tmp_path):rows=comparison.claw_rows()
    assert rows and all(r['candidate']!='validate_candidate' for r in rows)


def test_terminal_validation_report_uses_the_matching_seed_control(tmp_path):
    from scripts import report_progress_exploration_round355 as reporting
    def scores(folder,reward):
        folder.mkdir(parents=True)
        outcome=folder/'outcome.json';outcome.write_text(json.dumps(dict(physical_RPC={},
            output_charge_verified=True,actual_resources_verified=True)))
        (folder/'terminal_scores.json').write_text(json.dumps(dict(scores={'a':reward},selected_outcomes={'a':str(outcome)})))
    scores(tmp_path/'old',1)
    scores(tmp_path/'jobs/control',0)
    scores(tmp_path/'jobs/method',1)
    plan=dict(control_source=str(tmp_path/'old/terminal_scores.json'),
              validation_selection=dict(control_policy='fixed_explore'),jobs=[
        dict(id='control',policy='fixed_explore',seed=222,tasks=['a'],stage='validation',state='finished'),
        dict(id='method',policy='typed_adaptive_stall',seed=222,tasks=['a'],stage='validation',state='finished')])
    (tmp_path/'plan.json').write_text(json.dumps(plan))
    with patch.object(reporting,'R',tmp_path):reporting.main()
    rows=json.loads((tmp_path/'mechanism_report.json').read_text())['conditions']
    assert rows[-1]['paired_n']==1 and rows[-1]['method_paired_passes']==1
    assert rows[-1]['control_paired_passes']==0
