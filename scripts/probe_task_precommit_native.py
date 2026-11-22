"""Task-only memos and first actor action on four fixed tasks per model."""
import asyncio
from datetime import datetime,timezone
import json
from pathlib import Path

from power_agent.task_precommit_guide import TaskPrecommitGuide
from power_agent.practical_experience_agent import WORK_PROTOCOL
from scripts.run_research_expanded_boundary import ROOT,service

TASKS=['query-optimize','financial-document-processor','filter-js-from-html','nginx-request-logging']


async def probe(host,task,m,semaphore):
    async with semaphore:
        model,_=service(host)
        c=next(c for c in m['cells'] if c['arm']=='guide' and c['host']==host and c['task']==task)
        cfg=json.loads(Path(c['config']).read_text());kwargs=cfg['agents'][0]['kwargs']
        trajectory=json.loads(next(Path(c['job']).glob('*/agent/trajectory.json')).read_text())
        initial=trajectory['steps'][0]['message']
        instruction=initial.split('Task Description:\n',1)[1].split('\n\nCurrent terminal state:',1)[0].strip()
        directory=ROOT/'artifacts'/f'task_precommit_native_v3_remote{host}_{task}';directory.mkdir(exist_ok=True)
        actor=TaskPrecommitGuide(logs_dir=directory,model_name=model,**kwargs)
        memo=await actor._compile_precommit(instruction)
        guide,_=actor._experience_context.select(instruction);actor._llm.configure_experience(guide,1.,1.)
        response=await actor._llm.continue_action_response(prompt=initial+memo+WORK_PROTOCOL+guide,
            message_history=[],prefix_token_ids=[],prefix_base_logprobs=[],prefix_proposal_logprobs=[],
            prefix_target_logprobs=[],max_new_tokens=16384,sampling_temperature=1.,seed=c['seed'])
        commands,complete,feedback,_,_=actor._parse(response)
        valid=response.extra['generation_status']=='complete' and not feedback.startswith('ERROR:')
        assert actor.returned_budget.used==actor._precommit_returned_tokens+response.usage.completion_tokens
        saved=dict(task=instruction,memo=memo,response_content=response.content,
            commands=[a.keystrokes for a in commands],declared_complete=complete,
            response_reasoning=response.reasoning_content)
        path=directory/'native_response.json';path.write_text(json.dumps(saved,indent=2)+'\n')
        return dict(host=host,model=model,task=task,memo_valid=bool(memo),action_valid=valid,
            compiler_tokens=actor._precommit_returned_tokens,actor_tokens=response.usage.completion_tokens,
            all_returned_output_charged=True,total_returned_tokens=actor.returned_budget.used,
            command_count=len(commands),declared_complete=complete,response_path=str(path),
            tools_executed=False,guide_preserved=actor._llm.experience_guide==guide)


async def main():
    m=json.loads((ROOT/'artifacts/research_expanded_boundary_launch_20261011.json').read_text())
    semaphores={h:asyncio.Semaphore(4) for h in [153,161]}
    rows=await asyncio.gather(*(probe(h,t,m,semaphores[h]) for h in [153,161] for t in TASKS))
    out=dict(at=datetime.now(timezone.utc).isoformat(),rows=rows,
        passed=all(r['memo_valid'] and r['action_valid'] and r['guide_preserved'] for r in rows),
        hidden_verifier_used_online=False,concurrency_per_host=4,benchmark_gain_claim=False,
        scope='Four task contracts and initial public prompts per model. Memo validity means exact task quotations, not proof of requirement entailment. First tool commands not executed; no benchmark reward or counterfactual Q measured.')
    (ROOT/'artifacts/task_precommit_native_v3_20261011.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out),flush=True)


if __name__=='__main__':asyncio.run(main())
