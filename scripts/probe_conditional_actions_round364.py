"""Conditional action diagnostics, separate from official task evaluations.

Replay public baseline prefixes and their observed reasoning. Sample only the
following action text. Never execute sampled commands or consume verifier data.
"""
import argparse
import asyncio
import collections
from datetime import datetime, timezone
import importlib.util
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path.insert(0,str(ROOT))
from power_agent.progress_sampling_round355 import failure_kind
from power_agent.screen_feedback_signal_round167 import ERROR_LINE, ScreenFeedbackSignal
from scripts.shared_endpoint_actor_reservations import acquire, release

R=ROOT/'artifacts/progress_exploration_round355_20261025/conditional_actions_round364'
BASE=ROOT/'artifacts/research_supplement_round326_20261021/jobs/53_terminalbench_fixed_explore_s111'
PARSER=Path('/cpfs01/pnx/miniconda3/envs/tb2.1/lib/python3.12/site-packages/harbor/agents/terminus_2/terminus_json_plain_parser.py')
PROFILES={'fixed_action':(1.,.5),'precise_action':(.6,0.),'mild_action':(.8,.25),'hot_action':(1.2,1.)}
KINDS=('normal','precision','logical','runtime')
MODULE=None


def stamp():return datetime.now(timezone.utc).isoformat()


def parser():
    global MODULE
    if MODULE is None:
        spec=importlib.util.spec_from_file_location('conditional_action_parser364',PARSER)
        MODULE=importlib.util.module_from_spec(spec);sys.modules[spec.name]=MODULE;spec.loader.exec_module(MODULE)
    return MODULE.TerminusJSONPlainParser()


def assess(text):
    result=parser().parse_response(text)
    commands=[c.keystrokes for c in result.commands]
    checkable=[c for c in commands if c.strip() and not any(ord(ch)<32 and ch not in '\n\t\r' for ch in c)]
    # bash -n parses stdin; it does not execute substitutions or commands.
    shell_valid=all(subprocess.run(['bash','-n'],input=c,text=True,capture_output=True,
                                  timeout=3).returncode==0 for c in checkable)
    return dict(parser_accepted=not bool(result.error),auto_corrected='AUTO-CORRECTED' in result.warning,
                commands=commands,command_count=len(commands),shell_commands_checked=len(checkable),
                shell_syntax_valid=shell_valid if checkable else None,task_complete=result.is_task_complete)


def public_observation(prefix_text):
    users=re.findall(r'<\|im_start\|>user\n(.*?)<\|im_end\|>',prefix_text,re.S)
    if not users:return None
    text=users[-1]
    for marker in ('Current Terminal Screen:','New Terminal Output:'):
        if marker in text:return text[text.rfind(marker):]
    return None


def prepare():
    from transformers import AutoTokenizer
    R.mkdir(parents=True,exist_ok=True);R.chmod(0o700)
    existing=R/'manifest.json'
    if existing.exists():return json.loads(existing.read_text())
    tokenizer=AutoTokenizer.from_pretrained('/cpfs01/models/Qwen/Qwen3.5-35B-A3B',local_files_only=True)
    think_end=tokenizer.encode('</think>',add_special_tokens=False)[0]
    cache=json.loads((BASE/'terminal_scores.json').read_text())
    counts=collections.Counter();states=[]
    for task,outcome in sorted(cache['selected_outcomes'].items()):
        folder=Path(outcome).parent;requests=folder/'phase_recipe_requests_round190.jsonl'
        responses=folder/'physical-rpc.jsonl'
        if not requests.exists() or not responses.exists():continue
        candidates={};signal=ScreenFeedbackSignal();per_task=collections.Counter()
        with requests.open() as stream:
            for line in stream:
                row=json.loads(line);prefix=row['payload']['input_ids']
                if len(prefix)>24000:break
                observation=public_observation(tokenizer.decode(prefix,skip_special_tokens=False))
                if observation is None:continue
                _,original,delta=signal.update(observation)
                kind=failure_kind(delta,original) or 'normal'
                if counts[kind]>=4 or per_task[kind]>=4:continue
                candidates[row['serial']]=(row,kind);per_task[kind]+=1
        if not candidates:continue
        selected_this_task=set()
        remaining=set(candidates)
        with responses.open() as stream:
            for line in stream:
                if not remaining:break
                response=json.loads(line);serial=response.get('serial')
                if serial not in candidates:continue
                remaining.discard(serial)
                if response.get('input_mode')!='ordinary':continue
                row,kind=candidates[serial]
                if counts[kind]>=4 or kind in selected_this_task:continue
                ids=[int(x[1]) for x in response.get('usage',{}).get('output_token_logprobs',[])]
                if think_end not in ids:continue
                close=ids.index(think_end);action=ids[close+1:]
                if not action or len(action)>256:continue
                prefix=row['payload']['input_ids']+ids[:close+1]
                if len(prefix)>24000:continue
                state_id=f'state{len(states):02}'
                states.append(dict(id=state_id,task=task,kind=kind,input_ids=prefix,
                    source_request=str(requests),source_response=str(responses),serial=serial,
                    baseline_action_tokens=len(action),baseline_action=tokenizer.decode(action,skip_special_tokens=True)))
                counts[kind]+=1;selected_this_task.add(kind)
        if all(counts[k]>=4 for k in KINDS):break
    plan=json.loads((R.parent/'plan.json').read_text())
    data=dict(at=stamp(),states=states,counts=dict(counts),endpoints=plan['endpoints'],profiles=PROFILES,
        repetitions=3,max_new_tokens=512,maximum_diagnostic_calls_per_endpoint=2,
        selection='Task-name order, at most one state per task/kind, four per kind; baseline action <=256 tokens and prefix <=24000 tokens. No task rewards used.',
        interpretation='Conditional short-action format/diversity diagnostic; not autonomous task accuracy or a benchmark result.',
        admission='Only request when no benchmark slot is occupied on that endpoint; shared hard limit8 and at most2 diagnostic calls per endpoint.')
    existing.write_text(json.dumps(data,indent=2)+'\n');existing.chmod(0o600)
    return data


async def run():
    import httpx
    from transformers import AutoTokenizer
    for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY'):os.environ.pop(key,None)
    plan=prepare();tokenizer=AutoTokenizer.from_pretrained('/cpfs01/models/Qwen/Qwen3.5-35B-A3B',local_files_only=True)
    output=R/'results.jsonl';done={}
    if output.exists():
        for line in output.read_text().splitlines():
            row=json.loads(line)
            if row.get('status')=='completed':done.setdefault(row['id'],row)
    limits={e:asyncio.Semaphore(2) for e in plan['endpoints']}
    async def one(state,index,profile,rep):
        name=f"{state['id']}_{profile}_r{rep}"
        if name in done:return
        endpoint=plan['endpoints'][index%len(plan['endpoints'])]
        async with limits[endpoint]:
            claim=None
            while claim is None:
                claim=acquire(endpoint,1,name,'conditional-action364',require_idle=True)
                if claim is None:await asyncio.sleep(1)
            result=dict(id=name,at=stamp(),state=state['id'],task=state['task'],kind=state['kind'],profile=profile,
                        replicate=rep,endpoint=endpoint,benchmark_slots_at_admission=0)
            started=time.monotonic()
            try:
                temperature,presence=plan['profiles'][profile]
                params=dict(temperature=temperature,presence_penalty=presence,top_p=.95,top_k=20,
                    max_new_tokens=plan['max_new_tokens'],sampling_seed=36400000+index*1009+rep*17,
                    stop_token_ids=[248046,248044],skip_special_tokens=False,no_stop_trim=True,repetition_penalty=1.,min_p=0.)
                async with httpx.AsyncClient(trust_env=False,timeout=120) as client:
                    response=await client.post(endpoint+'/generate',json=dict(input_ids=state['input_ids'],sampling_params=params,require_reasoning=True,
                        return_logprob=True,return_text_in_logprobs=False,top_logprobs_num=0))
                    response.raise_for_status();meta=response.json()['meta_info']
                ids=[int(x[1]) for x in meta['output_token_logprobs']]
                text=tokenizer.decode([x for x in ids if x not in (248046,248044)],skip_special_tokens=False)
                result.update(status='completed',text=text,output_tokens=meta.get('completion_tokens',len(ids)),
                    input_tokens=meta.get('prompt_tokens'),finish_reason=(meta.get('finish_reason') or {}).get('type'),
                    assessment=assess(text),parameters=params)
            except Exception as exc:
                result.update(status='unknown',error_type=type(exc).__name__)
            finally:
                release(claim['token'],'conditional_diagnostic_finished');result['seconds']=time.monotonic()-started
                with output.open('a') as stream:stream.write(json.dumps(result,ensure_ascii=False)+'\n')
                output.chmod(0o600)
                if result['status']=='completed':done[name]=result
                status=dict(at=stamp(),pid=os.getpid(),completed=len(done),planned=len(plan['states'])*len(plan['profiles'])*plan['repetitions'])
                temporary=R/'status.tmp';temporary.write_text(json.dumps(status,indent=2)+'\n');temporary.replace(R/'status.json')
    await asyncio.gather(*(one(state,i,profile,rep) for i,state in enumerate(plan['states'])
        for profile in plan['profiles'] for rep in range(plan['repetitions'])))
    report(plan)


def report(plan=None):
    plan=plan or json.loads((R/'manifest.json').read_text());rows={}
    for line in (R/'results.jsonl').read_text().splitlines():
        row=json.loads(line)
        if row.get('status')=='completed':rows.setdefault(row['id'],row)
    cells=collections.defaultdict(set)
    for row in rows.values():cells[(row['state'],row['replicate'])].add(row['profile'])
    paired_cells={key for key,profiles in cells.items() if len(profiles)==len(plan['profiles'])}
    groups=[]
    for kind in KINDS:
        for profile in plan['profiles']:
            values=[r for r in rows.values() if r['kind']==kind and r['profile']==profile
                    and (r['state'],r['replicate']) in paired_cells]
            if not values:continue
            signatures=collections.defaultdict(set)
            for row in values:
                if row['assessment']['parser_accepted']:signatures[row['state']].add(tuple(row['assessment']['commands']))
            states={r['state'] for r in values}
            groups.append(dict(kind=kind,profile=profile,n=len(values),
                n_states=len(states),
                parser_accepted=sum(r['assessment']['parser_accepted'] for r in values),
                shell_syntax_valid=sum(r['assessment']['shell_syntax_valid'] is True for r in values),
                shell_syntax_checked=sum(r['assessment']['shell_syntax_valid'] is not None for r in values),
                truncated=sum(r['finish_reason']=='length' for r in values),
                mean_unique_command_tuples_per_state=sum(len(signatures[state]) for state in states)/len(states),
                mean_output_tokens=sum(r['output_tokens'] for r in values)/len(values)))
    data=dict(at=stamp(),completed=len(rows),paired_cells=len(paired_cells),groups=groups,notes=[plan['interpretation'],plan['selection'],
        'Commands were parsed only and never executed. Shell syntax and action diversity are proxies, not task correctness.',
        'Profile comparisons use matched state/replicate cells completed in every profile. Repeated samples are not independent task states.',
        'Fixed baseline reasoning is held constant. Replaying after its natural thought end resets the action-stage presence history in every profile.'])
    (R/'report.json').write_text(json.dumps(data,indent=2)+'\n')
    print(json.dumps(dict(completed=len(rows),groups=groups)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare-only',action='store_true');p.add_argument('--report-only',action='store_true');args=p.parse_args()
    if args.prepare_only:
        d=prepare();print(json.dumps(dict(states=len(d['states']),counts=d['counts'])))
    elif args.report_only:report()
    else:
        R.mkdir(parents=True,exist_ok=True)
        with (R/'runner.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            asyncio.run(run())
