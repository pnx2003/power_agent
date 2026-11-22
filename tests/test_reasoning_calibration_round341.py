import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from power_agent.research_sampling_round326 import POLICIES,policy_for,stage_plan
from scripts.calibrate_reasoning_boundaries_round341 import amend,thought_length
from scripts.run_terminal_research_round335 import build_config


def test_calibration_changes_only_new_candidates_and_preserves_originals():
    root=Path('/cpfs01/pnx/power_agent/artifacts/research_supplement_round326_20261021')
    path=root/'plan_before_round341.json'
    before=json.loads((path if path.exists() else root/'plan.json').read_text());after=amend(before)
    assert len(after['jobs'])==len(before['jobs'])
    changed=0
    for old,new in zip(before['jobs'],after['jobs']):
        if new.get('reasoning_calibration')!='round341':assert new==old;continue
        changed+=1
        assert new['policy_overrides']['length_boundary']==(512 if new['benchmark']=='terminalbench' else 128)
        assert new['tasks']==old['tasks'] and new['seed']==old['seed'] and new['id']==old['id']
    assert changed==15
    assert POLICIES['method'].length_boundary==8192


def test_profile_counts_reasoning_continuations_and_censors_unclosed_thoughts():
    stages=[dict(phase='short_thought',prefix_reply_tokens=0,returned_tokens=512,natural_thought_close=False),
            dict(phase='long_thought',prefix_reply_tokens=512,returned_tokens=50,natural_thought_close=True),
            dict(phase='action',prefix_reply_tokens=562,returned_tokens=5000,natural_thought_close=False)]
    assert thought_length(stages)==(562,True)
    assert thought_length(stages[:1])==(512,False)


def test_terminal_config_and_agent_resolve_the_same_calibrated_boundary():
    from power_agent.tb21_registered_sampling_round335 import RegisteredTerminalAgent,HybridLengthFeedbackAgent
    root=Path('/cpfs01/pnx/power_agent/artifacts/research_supplement_round326_20261021')
    template=next(iter(json.loads((root/'terminal_source_round335/templates.json').read_text()).values()))
    job=dict(policy='method_explore_first',seed=111,policy_overrides=dict(length_boundary=512))
    cfg=build_config(template,job,'example','http://127.0.0.1:18610/v1','probe',root/'probe')
    kwargs=cfg['agent']['kwargs'];assert kwargs['registered_policy_overrides']==dict(length_boundary=512)
    observed={}
    def parent_init(self,*a,**kw):observed.update(kw);self._llm=SimpleNamespace()
    with patch.object(HybridLengthFeedbackAgent,'__init__',parent_init):
        agent=RegisteredTerminalAgent.__new__(RegisteredTerminalAgent)
        agent.__init__(registered_policy=job['policy'],registered_policy_overrides=kwargs['registered_policy_overrides'],sampling_seed=111)
    policy=agent._llm.registered_policy
    assert policy==policy_for(job['policy'],job['policy_overrides'])
    assert stage_plan(policy,False,True,128,1000)[1]=='short_thought'
    assert stage_plan(policy,False,True,512,1000)[1]=='long_thought'
    assert 'registered_policy_overrides' not in observed
    assert POLICIES['method_explore_first'].length_boundary==128
