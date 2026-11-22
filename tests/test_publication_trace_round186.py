import asyncio
from types import SimpleNamespace

import pytest
from harbor.agents.terminus_2.terminus_2 import Terminus2
from power_agent.artifact_mcmc_power import ArtifactMCMCPower
from power_agent.publication_trace_round186 import install_final_only_publication_dump


@pytest.mark.parametrize('cancel',[False,True])
def test_actual_publication_finally_preserves_final_dump_and_all_steps(monkeypatch,cancel):
    writes=[]
    monkeypatch.setattr(Terminus2,'_dump_trajectory',lambda self:writes.append(list(self._trajectory_steps)))
    install_final_only_publication_dump()
    agent=object.__new__(ArtifactMCMCPower)
    agent._publishing=False
    agent._trajectory_steps=['normal']
    agent._dump_trajectory()
    assert writes==[['normal']]
    writes.clear()
    agent._trajectory_steps=[]
    agent._sampling_seed=1
    agent._max_episodes=100
    agent._session=object()
    original_session=agent._session
    agent._event=lambda *a,**kw:None

    async def sample(*args):return SimpleNamespace(turns=['first','second'])
    agent._sample_cumulative=sample

    async def publish(self,*args):
        for turn in self._selected_state.turns:
            self._trajectory_steps.append(turn)
            self._publish_index+=1
            self._dump_trajectory()
            if cancel:raise asyncio.CancelledError()
    monkeypatch.setattr(Terminus2,'_run_agent_loop',publish)
    call=ArtifactMCMCPower._run_agent_loop(agent,'task',None)
    if cancel:
        with pytest.raises(asyncio.CancelledError):asyncio.run(call)
    else:asyncio.run(call)
    assert writes==[] and not agent._publishing
    assert agent._session is original_session and agent._max_episodes==100
    agent._dump_trajectory()
    assert writes==[['first'] if cancel else ['first','second']]
