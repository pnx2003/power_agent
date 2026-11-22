import json
from power_agent import progress_sampling_round355 as sampling
from power_agent.skills_mainline_scale_round461 import install,add_ablations,CONFIGS
NAME='skills_typed_split_balanced_r2461'
add_ablations(NAME);install(sampling)
COMMAND=[json.dumps(dict(name='Bash',arguments=dict(command='pytest')))]

def test_syntax_failure_cools_actions_and_retains_thought_anchor():
    c=sampling.ProgressController(NAME);c.observe(True,COMMAND,'SyntaxError: invalid syntax')
    assert c.parameters(True)[0]['temperature']==.6
    assert c.parameters(False)[0]['temperature']==.3


def test_logical_failure_explores_thought_without_heating_actions():
    c=sampling.ProgressController(NAME);c.observe(True,COMMAND,'FAILED test_foo - AssertionError: wrong')
    thought,_=c.parameters(True);action,_=c.parameters(False)
    assert .6<thought['temperature']<=1.05 and 0<thought['presence_penalty']<=.4
    assert action['temperature']==.4 and action['presence_penalty']==0


def test_source_code_containing_failed_is_not_a_failure_trigger():
    c=sampling.ProgressController(NAME);c.observe(True,[json.dumps(dict(name='Read',arguments=dict(path='test.py')))],'FAILED test_example\nAssertionError: code sample')
    assert c.remaining==0 and c.parameters(True)[0]['temperature']==.6


def test_repeated_observation_triggers_and_clean_progress_decays():
    c=sampling.ProgressController(NAME)
    for _ in range(2):c.observe(False,COMMAND,'same test output')
    assert c.active_kind=='loop' and c.parameters(True)[0]['temperature']>.6
    for i in range(2):c.observe(False,[json.dumps(dict(name='Bash',arguments=dict(command=f'cat file{i}')))],f'new evidence {i}')
    assert c.remaining==0 and c.parameters(True)[0]['temperature']==.6


def test_each_component_ablation_changes_its_intended_channel():
    no_error=sampling.ProgressController(NAME+'_no_error');no_error.observe(True,COMMAND,'SyntaxError: invalid syntax');assert no_error.remaining==0
    no_loop=sampling.ProgressController(NAME+'_no_loop')
    for _ in range(3):no_loop.observe(False,COMMAND,'same output')
    assert no_loop.remaining==0
    t=sampling.ProgressController(NAME+'_temperature_only');t.observe(True,COMMAND,'FAILED test_x');assert t.parameters(True)[0]['presence_penalty']==0
    p=sampling.ProgressController(NAME+'_presence_only');p.observe(True,COMMAND,'FAILED test_x');assert p.parameters(True)[0]['temperature']==.6
    assert len([n for n in CONFIGS if n.endswith('461')])==18


def test_qualification_rejects_beating_base_but_losing_own_ablation(tmp_path,monkeypatch):
    from scripts import report_skills_mainline_scale_round461 as report
    from scripts.queue_skills_tuning_round416 import write,read
    monkeypatch.setattr(report,'RUN',tmp_path)
    jobs=[]
    for name,role,reward in [('base','common',.1),('candidate','candidate',.5),('candidate_no_loop','matched_ablation',.7)]:
        folder=tmp_path/name;folder.mkdir()
        write(folder/'manifest.json',dict(rows=[dict(task='a',valid=True,reward=reward)]))
        jobs.append(dict(id=name,tag='qwen35',phase='pilot',role=role,owner='candidate' if role=='matched_ablation' else None,policy=name,folder=str(folder),tasks=['a'],planned=1))
    write(tmp_path/'registration.json',dict(jobs=jobs))
    report.main()
    assert read(tmp_path/'selection.json')['qwen35']['selected']==['candidate']
    assert not read(tmp_path/'gates.json')['candidate']['passed']


def test_incomplete_paired_results_cannot_qualify():
    from scripts.report_skills_mainline_scale_round461 import comparison
    result=comparison({'a':1},{'a':0,'b':0},['a','b'])
    assert result['n']==1 and not result['complete'] and not result['passed']
