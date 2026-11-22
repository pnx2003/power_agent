"""Historical native-policy prefix value fidelity; no new candidate trajectories."""
import asyncio
from datetime import datetime,timezone
import json
import math
import os
from pathlib import Path
import sys

ROOT=Path('/cpfs01/pnx/power_agent');ART=ROOT/'artifacts'
sys.path[:0]=[str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
from power_agent.prefix_value_decoding_round127 import PrefixValueLLM
from power_agent.diagnostic_experience_power import ReturnedTokenBudget
from research.sampling.power_sampling import _Usage
from harbor.agents.terminus_2.terminus_json_plain_parser import TerminusJSONPlainParser
from scripts.shared_endpoint_actor_reservations import acquire,release

DEST=ART/'native_prefix_value_fidelity_round130_20261016'
ENDPOINT='http://109.22.128.147:18600/v1'

def save(path,d):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)

def prepare():
    protocol=DEST/'protocol.json'
    if protocol.exists():return json.loads(protocol.read_text())
    DEST.mkdir();labels=json.loads((ART/'historical_selection_round108_20261015/analysis_labels.json').read_text())['records']
    first={r['task']:r for r in labels if r['cohort']=='r90' and r['arm']=='base80k'}
    second={r['task']:r for r in labels if r['cohort']=='r95' and r['arm']=='base80k'}
    tasks=sorted(first.keys()&second.keys());parser=TerminusJSONPlainParser();cases=[]
    for task in tasks:
        for source in [first[task],second[task]]:
            directory=Path(source['outcome']).parent
            accepted=json.loads((directory/'agent/accepted_state.json').read_text())['selected_sample_ids']
            events={e['sample_id']:e for line in (directory/'agent/cumulative_mcmc_events.jsonl').read_text().splitlines() if (e:=json.loads(line)).get('event')=='sample'}
            eligible=next((i for i,sid in enumerate(accepted) if i>=2 and len(events[sid]['completion_token_ids'])>256),None)
            case=dict(task=task,candidate_id=source['candidate_id'],source_outcome=source['outcome'],seed=source['seed'],future_reward_for_analysis_only=source['reward'],eligible=eligible is not None)
            if eligible is not None:
                event=events[accepted[eligible]];observations=[]
                for sid in accepted[max(0,eligible-3):eligible]:
                    prior=events[sid];parsed=parser.parse_response(prior['response'])
                    observations.append(dict(commands=[c.keystrokes for c in parsed.commands] if not parsed.error else [],output=prior['terminal_output'][-3000:]))
                case.update(sample_id=event['sample_id'],turn_index=eligible,partial_ids=event['completion_token_ids'][:256],next_token=event['completion_token_ids'][256],observations=observations)
            cases.append(case)
    data=dict(registered_at=datetime.now(timezone.utc).isoformat(),cases=cases,tasks=tasks,endpoint=ENDPOINT,estimator='Exactly the frozen round127 task/public-state/unfinished-prefix A/B value function.',
        selection='All common tasks with ordinary native-policy trajectories from existing r90/r95. First retained response with>=257tokens after at least2 earlier responses. No eligibility/outcome-dependent changes.',
        diagnostics_only=True,new_trajectories=0,training_updates=0,online_sampler_changes=0,
        limitations=['Historical seen tasks,not independent confirmation.','One realized future outcome is a noisy label for a value expectation.','The observed continuation token need not be in the runtime top8 support.','First eligible prefixes can occur at different progress points; this is association,not causal action-value ground truth.'])
    save(protocol,data);return data


async def main():
    p=prepare();state=dict(pid=os.getpid(),phase='waiting_shared_slot',planned=len(p['cases']),at=datetime.now(timezone.utc).isoformat());save(DEST/'state.json',state)
    claim=None
    while claim is None:
        claim=acquire(ENDPOINT,1,'prefix-value-fidelity-round130','prefix-value-fidelity')
        if claim is None:await asyncio.sleep(5)
    state['phase']='scoring_fixed_prefixes';save(DEST/'state.json',state)
    os.environ.setdefault('OPENAI_API_KEY','local')
    model=PrefixValueLLM(model_name='Qwen/Qwen3.5-35B-A3B',api_base=ENDPOINT,tokenizer_path='/cpfs01/models/Qwen/Qwen3.5-35B-A3B',alpha=1.,proposal_temperature=1.,max_tokens=80000,mcmc_steps=0,direct_action_mode=False,action_prefill_mode=False)
    model.returned_budget=ReturnedTokenBudget(1000000000);model.configure_experience('',1.,1.)
    costs=dict(requests=0,responses=0,known_input_tokens=0,known_output_tokens=0)
    async def request(req):costs['requests']+=1
    async def response(resp):
        await resp.aread();rows=resp.json();rows=rows if isinstance(rows,list) else [rows];metas=[r.get('meta_info',{}) for r in rows];costs['responses']+=1
        costs['known_input_tokens']+=sum(m.get('prompt_tokens',0) for m in metas);costs['known_output_tokens']+=sum(m.get('completion_tokens',0) for m in metas)
        with (DEST/'physical-rpc.jsonl').open('a') as f:f.write(json.dumps(dict(status=resp.status_code,usage=metas))+'\n')
    model._client.event_hooks['request']=[request];model._client.event_hooks['response']=[response]
    results=[]
    try:
        for case in p['cases']:
            if not case['eligible']:
                results.append(dict(task=case['task'],candidate_id=case['candidate_id'],eligible=False));continue
            target=DEST/(case['candidate_id']+'.json')
            if target.exists():raise RuntimeError('Preserve existing returned value, do not rescore')
            model.process_task=(Path('/cpfs01/pnx/terminal-bench-2-1/tasks')/case['task']/'instruction.md').read_text()
            model.process_observations=case['observations']
            # Outcome and seed are never passed to _values / _critic_inputs.
            value,logs=await model._values(case['partial_ids'],[case['next_token']],_Usage())
            record=dict(task=case['task'],candidate_id=case['candidate_id'],eligible=True,value=value[0],label_logprobs=logs,future_reward=case['future_reward_for_analysis_only'],seed=case['seed'],sample_id=case['sample_id'])
            save(target,record);results.append(record);state.update(completed=len(results),costs=costs);save(DEST/'state.json',state)
        mixed=[]
        for task in p['tasks']:
            pair=[r for r in results if r['task']==task and r['eligible']]
            if len(pair)==2 and pair[0]['future_reward']!=pair[1]['future_reward']:
                good=next(r for r in pair if r['future_reward']==1);bad=next(r for r in pair if r['future_reward']==0)
                mixed.append(dict(task=task,success_value=good['value'],failure_value=bad['value'],correct=good['value']>bad['value'],tie=good['value']==bad['value']))
        analysis=dict(complete=True,planned_prefixes=len(p['cases']),eligible_prefixes=sum(r['eligible'] for r in results),same_task_mixed_pairs=len(mixed),correct=sum(r['correct'] for r in mixed),ties=sum(r['tie'] for r in mixed),pairs=mixed,costs=costs,limitations=p['limitations'])
        save(DEST/'analysis.json',analysis);state.update(phase='complete',costs=costs)
    finally:
        await model._client.aclose();release(claim['token'],'prefix_value_fidelity_finished');save(DEST/'state.json',state)


if __name__=='__main__':asyncio.run(main())
