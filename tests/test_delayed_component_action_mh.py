import asyncio
import math
from types import SimpleNamespace

import pytest

from power_agent.delayed_component_action_mh import DelayedComponentActionMH
from power_agent.base_reference_action_mh import binary_success_log_potential


def actor(values,draw):
    agent = object.__new__(DelayedComponentActionMH)
    agent._public_value_lambda = 4.
    agent._reference_value_tilt = 'binary_success_mgf'
    agent._public_values = dict(zip(['current','proposed'],values))
    agent._value_prompt = lambda state: state.key
    agent._rng = SimpleNamespace(random=lambda:draw)
    agent._event = lambda *args,**kwargs:None
    agent._delayed_stage1_passed = False
    agent._experience_proposal_weight = .5
    agent._density_requests = 0
    agent._public_value_score_backend = 'prefill_choices'
    async def critic(*args):pass
    agent._prepare_exact_comparison = critic
    return agent


def states():
    return [SimpleNamespace(key='current'),SimpleNamespace(key='proposed')]


def test_first_stage_rejection_does_not_request_cross_density():
    agent = actor([.9,.1],.99)
    async def density(*args):pytest.fail('Rejected first stage requested density')
    agent._prepare_action_density = density
    proposed = SimpleNamespace(extra=dict(reference_proposal_component='memory'))
    passed = asyncio.run(agent._prepare_action_comparison(None,None,None,proposed,states()))
    assert not passed and not agent._delayed_stage1_passed


@pytest.mark.parametrize('component', ['memory','original'])
def test_second_stage_removes_already_applied_value_factor(component):
    agent = actor([.1,.9],.9)
    density_calls = []
    async def density(*args):
        density_calls.append(True)
        agent._action_density = dict(p0_current=-2.,p0_proposed=-3.,qm_current=-4.,qm_proposed=-2.)
    agent._prepare_action_density = density
    proposed = SimpleNamespace(extra=dict(reference_proposal_component=component))
    passed = asyncio.run(agent._prepare_action_comparison(None,None,None,proposed,states()))
    assert passed and len(density_calls)==1
    ratio = agent._action_log_ratio(None,proposed,[.1,.9])
    assert ratio == pytest.approx(-3. if component=='memory' else 0.)
    assert agent._delayed_stage1_log_ratio == pytest.approx(binary_success_log_potential(.9,4.)-binary_success_log_potential(.1,4.))
