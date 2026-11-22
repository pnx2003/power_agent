"""Native public-value preflight before any real benchmark actor is launched."""
import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace

from power_agent.value_guided_experience_mh import ValueGuidedExperienceMH
from scripts.run_research_value_mh import prepare,ROOT


async def probe(cell,score_backend=None):
    spec=json.loads(Path(cell['config']).read_text())['agents'][0]
    if score_backend is not None:
        spec['kwargs']['public_value_score_backend']=score_backend
    directory=ROOT/'artifacts'/f'research_value_mh_preflight_remote{cell["host"]}'
    directory.mkdir(exist_ok=True)
    agent=ValueGuidedExperienceMH(logs_dir=directory,model_name=spec['model_name'],**spec['kwargs'])
    agent._task_instruction='Write the integer 2 to /app/answer.txt, then check it.'
    agent._sampling_deadline=time.monotonic()+180
    agent._proposal_spent_sec=0.
    agent._stage=0
    def state(output):
        turn=SimpleNamespace(commands=[SimpleNamespace(keystrokes='cat /app/answer.txt')],
            terminal_output=output,complete=False,response=SimpleNamespace(extra={'target_logprobs':[-1.]}),
            proposal_logprobs=[-1.])
        return SimpleNamespace(turns=[turn],partial=None)
    bad,good=state('3'),state('2')
    await agent._prepare_exact_comparison(bad,good)
    before=agent.returned_budget.used
    await agent._prepare_exact_comparison(bad,good)
    assert agent.returned_budget.used==before
    values=[agent._public_values[agent._value_prompt(s)] for s in (bad,good)]
    scores=[agent._exact_scores(s) for s in (bad,good)]
    assert agent._fixed_alpha==agent._experience_beta==1.
    assert all(0<=v<=1 for v in values)
    assert all(abs(score[0]-(-1.+4.*v))<1e-12 for score,v in zip(scores,values))
    return dict(host=cell['host'],values=values,cache_reused=True,
        critic_completion_tokens=agent._critic_completion_tokens,target_scores=scores,
        score_backend=agent._public_value_score_backend,
        critic_wall_seconds=agent._critic_wall_seconds,
        lambda_reward=4.,likelihood_power=1.,scope='Synthetic public evidence, native availability and score alignment only.')


async def main():
    m=prepare();cells=[next(c for c in m['cells'] if c['host']==h and c['arm']=='value_mh') for h in (145,152)]
    rows=await asyncio.gather(*(probe(c) for c in cells))
    out=dict(probes=rows,passed=True)
    (ROOT/'artifacts/research_value_mh_native_preflight_20261011.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out))


if __name__=='__main__':asyncio.run(main())
