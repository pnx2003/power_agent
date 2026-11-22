import asyncio
import itertools
import math
from random import Random
from types import SimpleNamespace

import pytest
from harbor.agents.terminus_2.terminus_2 import Command

from power_agent.cost_aware_cut_kernel import cost_aware_cut_probabilities
from power_agent.cost_aware_token_power import CostAwareTokenPower
from power_agent.executable_token_power import ExecutableTokenPower
from power_agent.factorial_artifact_mcmc_power import ExactPolicyState
from power_agent.mirror_fallback_environment import MirrorFallbackAgentBayEnvironment
from power_agent.power_mh_kernel import log_mh_ratio
from pnx.agentbay_env import AgentBayEnvironment
from scripts.run_tb21_v75_cost_aware_token_power import build_config
from tests.test_decision_cut_kernel import scores


@pytest.mark.parametrize('temperature', [.5, .8])
def test_runtime_arms_share_target_and_only_change_temperature(tmp_path, monkeypatch, temperature):
    monkeypatch.setenv('OPENAI_API_KEY', 'test-only-no-network')
    config=build_config(temperature)
    a=config.agents[0]
    agent=CostAwareTokenPower(logs_dir=tmp_path,model_name=a.model_name,**a.kwargs)
    assert agent._fixed_alpha == 2.
    assert agent._proposal_temperature == agent._incumbent_temperature == temperature
    assert config.n_concurrent_trials == a.n_concurrent == 8
    assert len(config.datasets[0].task_names) == 16
    assert len(config.agents) == config.n_attempts == 1
    assert agent._mcmc_steps == 8
    assert agent._llm.max_tokens == 80000
    assert agent._transition_cache_size == 0
    assert agent._decode_ledger.remaining() is None
    assert not agent.REVIEW_ENABLED and not agent._final_candidate_selection
    assert not agent._exact_stop_search_on_terminal
    assert config.environment.kwargs['pull_stall_timeout_sec'] == 600
    assert config.environment.kwargs['pull_timeout_sec'] == 4800


@pytest.mark.parametrize('n', [4, 40000, 100000])
def test_only_old_write_does_not_renormalize_deep_mass(n):
    cuts=list(range(n))
    law=cost_aware_cut_probabilities(cuts,n,[0.]*n,[0],[0])
    assert sum(law.values()) == pytest.approx(1.)
    assert all(p > 0 for p in law.values())
    if n > 8192:
        assert law[0] < .4 * (8192/n)**2 + .00001
        expected=sum((n-c)*p for c,p in law.items())
        assert expected < 5300  # recent restorable support exists in this fixture


def test_near_implementation_still_receives_structural_mass():
    n=3495
    law=cost_aware_cut_probabilities(list(range(n)),n,[0.]*n,[0,340,2056,2602],[340])
    assert law[340] >= .275
    # Empty completion starts receive no structural component.
    assert law[2232] < .002


def test_actual_error_boundary_and_reverse_hook_use_proposal_state():
    agent=object.__new__(CostAwareTokenPower)
    agent._cost_cut_parameters=(2,4,8,8)
    agent._rng=Random(75)
    events=[]
    agent._event=lambda name,**data:events.append((name,data))
    def turn(text,output):
        return SimpleNamespace(commands=[Command(text,1.)],terminal_output=output,
            response=SimpleNamespace(completion_token_ids=[1,2]),base_logprobs=[-.1,-2.])
    state=ExactPolicyState([turn('cat > solution.py',''),turn('python solution.py','Traceback (most recent call last):\nValueError')],
        [SimpleNamespace(image='restorable') for _ in range(3)])
    changed=ExactPolicyState([turn('cat > solution.py',''),turn('python solution.py','all good')],
        state.checkpoints)
    cuts=agent._restorable_token_cuts(state)
    assert agent._failure_boundaries(state) == [2]
    assert agent._state_cut_probability(state,2,cuts) > agent._state_cut_probability(changed,2,cuts)
    for _ in range(50):
        cut,prob=agent._draw_state_cut(state,cuts)
        assert prob == agent._state_cut_probability(state,cut,cuts)
    assert any(name=='cost_aware_token_cut_draw' and data['is_public_failure_boundary'] for name,data in events)


def enumerated_matrix(states,base,q,laws,temperature,score_fn):
    pi=[math.exp(2*sum(b)) for b in base]
    pi=[p/sum(pi) for p in pi]
    n=len(states)
    matrix=[[0.]*n for _ in states]
    wrong=[[0.]*n for _ in states]
    for i,x in enumerate(states):
        for cut in range(len(x)):
            prefix_q=sum(score_fn(x[:cut],temperature))
            for j,y in enumerate(states):
                if len(y) <= cut or x[:cut] != y[:cut]:
                    continue
                proposal=laws[i][cut]*math.exp(q[j]-prefix_q)
                for m,reverse in ((matrix,laws[j][cut]),(wrong,laws[i][cut])):
                    ratio=log_mh_ratio(2.,sum(base[i]),sum(base[j]),q[i],q[j],laws[i][cut],reverse)
                    acceptance=min(1.,math.exp(ratio))
                    m[i][j]+=proposal*acceptance
                    m[i][i]+=proposal*(1-acceptance)
    assert all(sum(row)==pytest.approx(1.) for row in matrix)
    assert max(abs(pi[i]*matrix[i][j]-pi[j]*matrix[j][i]) for i in range(n) for j in range(n)) < 1e-14
    assert max(abs(sum(pi[i]*matrix[i][j] for i in range(n))-pi[j]) for j in range(n)) < 1e-14
    assert max(abs(sum(pi[i]*wrong[i][j] for i in range(n))-pi[j]) for j in range(n)) > 1e-5


@pytest.mark.parametrize('temperature',[.5,.8])
def test_finite_kernel_with_state_dependent_roles_and_public_errors(temperature):
    states=list(itertools.product((0,1),repeat=4))
    base=[scores(s) for s in states]
    q=[sum(scores(s,temperature)) for s in states]
    laws=[cost_aware_cut_probabilities(list(range(4)),4,b,
        [0]+[i for i in range(1,4) if s[i-1]],
        [i for i in range(1,4) if s[i-1] and s[i]],
        [0] if s[0] else [],2,2,2,2) for s,b in zip(states,base)]
    enumerated_matrix(states,base,q,laws,temperature,scores)


@pytest.mark.parametrize('temperature',[.5,.8])
def test_variable_eos_lengths_recompute_global_mass_and_normalizers(temperature):
    states=[(0,),(1,0),(1,1)]
    def eos_scores(s,t=1.):
        result=[]
        for i,bit in enumerate(s):
            p0=.3 if i==0 else .8
            a,b=p0**(1/t),(1-p0)**(1/t)
            result.append(math.log(b/(a+b) if bit else a/(a+b)))
        return result
    base=[eos_scores(s) for s in states]
    q=[sum(eos_scores(s,temperature)) for s in states]
    laws=[cost_aware_cut_probabilities(list(range(len(s))),len(s),b,[0],
        [0] if s[-1] else [],[0] if not s[-1] else [],1,1,1,1) for s,b in zip(states,base)]
    enumerated_matrix(states,base,q,laws,temperature,eos_scores)


def test_checkpoint_cwd_failure_uses_existing_terminal_recovery_once(monkeypatch):
    calls=[]
    async def save(self,branches,index,session,sample_id):
        calls.append('save')
        if calls==['save']:
            raise RuntimeError('Could not capture checkpoint cwd:  ')
        return 'checkpoint'
    async def ensure_live():
        calls.append('inspect/recover')
    monkeypatch.setattr(ExecutableTokenPower,'_save_checkpoint',save)
    agent=object.__new__(CostAwareTokenPower)
    agent._event=lambda *args,**kwargs:None
    result=asyncio.run(agent._save_checkpoint(None,0,SimpleNamespace(ensure_live=ensure_live),1))
    assert result=='checkpoint'
    assert calls==['save','inspect/recover','save']


def test_second_pull_route_keeps_task_image_and_existing_layer_cache(monkeypatch):
    calls=[]
    async def pull(self,image,attempt,timeout_sec):
        calls.append(('pull',image,attempt,self._registry_mirror))
    async def configure():
        calls.append(('configure',agent._registry_mirror,agent._docker_installed))
    monkeypatch.setattr(AgentBayEnvironment,'_pull_image_once',pull)
    agent=object.__new__(MirrorFallbackAgentBayEnvironment)
    agent._registry_mirror='https://docker.1panel.live'
    agent._docker_installed=True
    agent._ensure_docker=configure
    agent.logger=SimpleNamespace(warning=lambda *args:None)
    asyncio.run(agent._pull_image_once('same-image',1,4800))
    asyncio.run(agent._pull_image_once('same-image',2,4000))
    assert calls==[('pull','same-image',1,'https://docker.1panel.live'),
                   ('configure','',False),('pull','same-image',2,'')]
