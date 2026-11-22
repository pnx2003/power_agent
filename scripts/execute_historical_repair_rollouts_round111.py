"""Execute saved actions and a reasoned repair on common replayed public states.

Three filesystem branches, up to one additional repair step each. Public probes
measure local effects, not hidden benchmark success or exact causal policy Q.
"""
import asyncio
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import sys
import time

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path[:0]=[str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
OUT=ROOT/'artifacts/historical_repair_rollouts_round111_20261015'
API='http://127.0.0.1:18610'
SYSTEM='''You are solving the original terminal task in a real Linux environment.
Use the original requirements and actual public execution evidence to repair the
current implementation. Diagnose the cause; a missing error message or a printed
success claim is not a repair. Return a JSON object containing analysis, plan,
commands (keystrokes ending in newline and duration in seconds), task_complete:false.
Choose concrete executable commands that make progress and verify their effect.
No hidden evaluator is available. Preserve useful work already present.'''
CACHED_GENERATIONS=None
CACHE_ONLY=False
REPLAY_IDLE_PACING=False


def stamp():return datetime.now(timezone.utc).isoformat()


def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n');temp.replace(path)


def parsed_commands(text):
    """Preserve commands verbatim when Qwen emits its alternate tool envelope."""
    from harbor.agents.terminus_2.terminus_json_plain_parser import TerminusJSONPlainParser
    content=text.split('</think>',1)[-1].replace('<|im_end|>','').strip()
    parsed=TerminusJSONPlainParser().parse_response(content)
    if not parsed.error and parsed.commands:
        return [dict(keystrokes=c.keystrokes,duration=c.duration) for c in parsed.commands],None,'plain_json'
    # A real continuation omitted analysis/plan but supplied a complete command
    # object. Those prose fields are not required to execute the returned action.
    json_fences=re.findall(r'```json\s*\n(.*?)\n```',content,re.S)
    for block in ([content]+json_fences):
        try:
            value=json.loads(block)
            commands=value.get('commands') if isinstance(value,dict) else None
            if (isinstance(commands,list) and commands and all(isinstance(c,dict)
                    and isinstance(c.get('keystrokes'),str) and isinstance(c.get('duration'),(int,float))
                    for c in commands)):
                return commands,None,'command_json_without_prose_fields'
        except json.JSONDecodeError:pass
    blocks=re.findall(r'<tool_call>\s*command\s*(\[.*?)(?=</tool_call>|\Z)',content,re.S)
    if len(blocks)==1:
        try:
            values,_=json.JSONDecoder().raw_decode(blocks[0])
            if (isinstance(values,list) and values and all(isinstance(v,dict)
                    and isinstance(v.get('keystrokes'),str) and isinstance(v.get('duration'),(int,float))
                    for v in values)):
                return values,None,'verbatim_command_tool_array'
        except json.JSONDecodeError:pass
    # The saved heap response emitted a command-list history fragment with
    # its opening '[' missing. Read only the complete returned command objects;
    # the model's trailing 'observed' field is never treated as a tool result.
    fragments=re.findall(r'<tool_call>\s*(\{.*?)(?=</tool_call>|\Z)',content,re.S)
    if len(fragments)==1:
        try:
            values,_=json.JSONDecoder().raw_decode('['+fragments[0])
            if (isinstance(values,list) and values and all(isinstance(v,dict)
                    and isinstance(v.get('keystrokes'),str) and isinstance(v.get('duration'),(int,float))
                    for v in values)):
                return values,None,'verbatim_tool_command_list_fragment'
        except json.JSONDecodeError:pass
    # Actual round116 output: a single explicitly executable Python shell
    # heredoc, fenced as Python, rather than the requested action JSON.
    fences=re.findall(r'```[^\n]*\n(.*?)\n```',content,re.S)
    if len(fences)==1:
        block=fences[0].strip('\n')
        lines=block.splitlines()
        start=re.fullmatch(r"python(?:3)?\s*<<\s*['\"]?([A-Za-z_][A-Za-z_0-9]*)['\"]?\s*",lines[0]) if lines else None
        if start and lines[-1].strip()==start.group(1):
            return [dict(keystrokes=block+'\n',duration=1.0)],None,'single_fenced_shell_heredoc'
        # Actual bn-fit-modify continuation writes a shell heredoc and then
        # runs that file. Preserve the complete returned shell block verbatim.
        write=re.fullmatch(r"cat\s*>\s*(/[^\s]+)\s*<<\s*['\"]?([A-Za-z_][A-Za-z_0-9]*)['\"]?\s*",lines[0]) if lines else None
        if (write and write.group(2) in [line.strip() for line in lines[1:-1]]
                and re.fullmatch(r'python(?:3)?\s+'+re.escape(write.group(1))+r'(?:\s+2>&1)?',lines[-1])):
            return [dict(keystrokes=block+'\n',duration=1.0)],None,'single_fenced_shell_heredoc'
    return [],parsed.error,'unparsed'


async def generate(instruction,history,directory,name):
    import httpx
    from tokenizers import Tokenizer
    from scripts.shared_endpoint_actor_reservations import acquire,release
    if CACHED_GENERATIONS is not None:
        cached=CACHED_GENERATIONS/directory.name/(name+'-generation.json')
        if not cached.exists():
            cached=CACHED_GENERATIONS/(name+'-generation.json')
        if cached.exists():
            previous=json.loads(cached.read_text());commands,error,mode=parsed_commands(previous.get('response',''))
            valid=bool(commands and previous.get('finish_reason',{}).get('type')=='stop'
                       and '</think>' in previous.get('response',''))
            record=dict(previous,commands=commands if valid else [],valid_action=valid,parse_error=error,
                command_envelope=mode,reused_generation=str(cached),new_model_requests=0,
                cached_unusable_response_retained=not valid,
                original_prompt_tokens=previous.get('prompt_tokens'),original_completion_tokens=previous.get('completion_tokens'),
                prompt_tokens=0,completion_tokens=0)
            save(directory/(name+'-generation.json'),record);return record
    if CACHE_ONLY:
        raise RuntimeError('Cache-only diagnostic has no saved response; generation is disabled')
    tokenizer=Tokenizer.from_file('/cpfs01/models/Qwen/Qwen3.5-35B-A3B/tokenizer.json')
    user='ORIGINAL TASK:\n'+instruction+'\nPUBLIC EXECUTION HISTORY:\n'+json.dumps(history,ensure_ascii=False)
    prompt='<|im_start|>system\n'+SYSTEM+'<|im_end|>\n<|im_start|>user\n'+user+'<|im_end|>\n<|im_start|>assistant\n<think>\n'
    tokens=tokenizer.encode(prompt,add_special_tokens=False).ids
    if len(tokens)+96000>=262144:
        raise RuntimeError('Full public context does not fit the registered 96k reply allowance')
    claim=None
    while claim is None:
        claim=acquire(API+'/v1',1,'r111-'+directory.name+'-'+name,'historical-public-execution-rollout')
        if claim is None:await asyncio.sleep(3)
    record=dict(phase='submitted',started_at=stamp(),prompt=prompt,requested_max_new_tokens=96000,
                hidden_grades_included=False,model='Qwen3.5-35B-A3B',input_tokens=len(tokens))
    path=directory/(name+'-generation.json');save(path,record)
    try:
        started=time.monotonic()
        async with httpx.AsyncClient(timeout=14400.,trust_env=False) as client:
            response=await client.post(API+'/generate',json=dict(input_ids=tokens,
                sampling_params=dict(max_new_tokens=96000,temperature=1.,top_p=1.,top_k=-1,
                                     sampling_seed=2026106101),return_logprob=False))
            response.raise_for_status();data=response.json()
        text=data.get('text','');commands,error,mode=parsed_commands(text)
        complete=data['meta_info'].get('finish_reason',{}).get('type')=='stop' and '</think>' in text
        record.update(phase='complete',elapsed_sec=time.monotonic()-started,response=text,
                      prompt_tokens=data['meta_info']['prompt_tokens'],
                      completion_tokens=data['meta_info']['completion_tokens'],
                      valid_action=bool(complete and commands),command_envelope=mode,
                      parse_error=error,finish_reason=data['meta_info'].get('finish_reason'),commands=commands)
        save(path,record)
        return record
    except BaseException as error:
        record.update(phase='incomplete',error=type(error).__name__+': '+str(error)[-600:],finished_at=stamp())
        save(path,record);raise
    finally:release(claim['token'],'public_execution_generation_finished')


async def run_case(spec):
    from harbor.models.task.task import Task
    from harbor.models.trial.paths import TrialPaths
    from power_agent.artifact_session import ArtifactTmuxSession
    from research.agents.public_prefix_branch_smc_20260830 import AgentBayBranchEnvironmentView
    from scripts.tb21_classic_store_recovery_round89 import ClassicStoreEnvironment
    name=spec['task'];directory=OUT/(name+'-g'+str(spec['generation']));directory.mkdir(exist_ok=False)
    manifest=json.loads((ROOT/'artifacts/tb21_full80k_manifest_qwen35_round90_20261014.json').read_text())
    row=next(r for r in manifest['rows'] if r['stage']=='full89' and r['task']==name and r['arm']=='full_semantic80k')
    config=json.loads(Path(row['configuration']).read_text());task=Task(Path(config['task']['path']))
    instruction=(Path(config['task']['path'])/'instruction.md').read_text()
    env=ClassicStoreEnvironment(environment_dir=task.paths.environment_dir,
        environment_name='repair-rollout-r111-'+name,session_id='repair-rollout-r111-'+name,
        trial_paths=TrialPaths(directory),task_env_config=task.config.environment,**config['environment']['kwargs'])
    state=dict(pid=os.getpid(),task=name,phase='starting_original_image',started_at=stamp(),
               branches=[],prefix_batches_replayed=0,official_grader_used=False,
               task_timeout_sec=task.config.agent.timeout_sec)
    def update(**kw):
        state.update(kw,updated_at=stamp());save(directory/'result.json',state)
    def terminal(environment):
        return ArtifactTmuxSession(session_name='terminus-2',environment=environment,
            logging_path=PurePosixPath('/logs/agent/repair-rollout.pane'),
            local_asciinema_recording_path=None,remote_asciinema_recording_path=None,
            pane_width=160,pane_height=40,user=env.default_user)
    async def execute(session,commands):
        for command in commands:
            await session.send_keys(command['keystrokes'],block=False,min_timeout_sec=command['duration'])
        return await session.get_incremental_output()
    async def body():
        session=terminal(env);await session.start();history=[]
        for old in spec['prefix']:
            if REPLAY_IDLE_PACING:
                # Replaying past waiting time is unnecessary once the actual
                # foreground process has exited. Preserve all command strings.
                for command in old['commands']:
                    if command['keystrokes']:
                        await session.send_keys(command['keystrokes'],block=False,
                            min_timeout_sec=min(command['duration'],.25))
                    await env._wait_for_idle_tmux_tree(env._container_name,'terminus-2',
                        timeout_sec=task.config.agent.timeout_sec)
                output=await session.get_incremental_output()
            else:
                output=await execute(session,old['commands'])
            history.append(dict(commands=old['commands'],observed=output))
            update(phase='replaying_public_prefix',prefix_batches_replayed=len(history))
        before=await session.capture_pane(capture_entire=False)
        (directory/'public-before.txt').write_text(before)
        if spec['expected_error'] not in before:
            update(phase='recorded_error_not_reproduced',valid_comparison=False);return
        # This proposal is conditioned only on original requirements and the
        # actually replayed public prefix. No original candidate grades are used.
        update(phase='generating_reasoned_repair')
        repair=await generate(instruction,history+[dict(current_screen=before)],directory,'new_repair')
        if not repair['valid_action']:
            update(phase='invalid_new_repair_action',valid_comparison=False);return
        branches=await env.create_branch_set(3,idle_tmux_session='terminus-2')
        roles=['primary','proposal','reasoned_repair']
        actions=[spec['event']['primary']['commands'],spec['event']['proposal']['commands'],repair['commands']]
        for index,(role,commands) in enumerate(zip(roles,actions)):
            view=AgentBayBranchEnvironmentView(env,branches,index)
            await view.exec('rm -rf /tmp/tmux-*',user='root',timeout_sec=30)
            child=terminal(view);await child.start()
            await child.send_keys('cd -- '+shlex.quote(branches.canonical_shell_state.cwd)+'\n',min_timeout_sec=.5)
            if name=='bn-fit-modify':await child.send_keys('source /app/venv/bin/activate\n',min_timeout_sec=.5)
            await env.require_branch_shell_state_equivalent(branches,index,'terminus-2')
            observed=await execute(child,commands)
            await env._wait_for_idle_tmux_tree(branches.branch_containers[index],'terminus-2',timeout_sec=120)
            observed+='\n'+await child.get_incremental_output()
            local_history=history+[dict(commands=commands,observed=observed)]
            record=dict(role=role,canonical_shell_equivalence=True,public_steps=[])
            state['branches'].append(record)
            for depth in range(2):
                probe=await view.exec(spec['public_probe'],user=env.default_user,timeout_sec=120)
                evidence=dict(depth=depth,exit_code=probe.return_code,stdout=probe.stdout or '',stderr=probe.stderr or '')
                record['public_steps'].append(evidence)
                update(phase='public_rollout_'+role)
                if probe.return_code==0 or depth==1:break
                local_history.append(dict(public_diagnostic=spec['public_probe'],observed=evidence))
                followup=await generate(instruction,local_history,directory,role+'_followup')
                if not followup['valid_action']:
                    record['followup_invalid']=True
                    record['followup_source_phase']=followup.get('phase')
                    record['followup_cached_unusable']=followup.get('cached_unusable_response_retained',False)
                    break
                observed=await execute(child,followup['commands'])
                await env._wait_for_idle_tmux_tree(branches.branch_containers[index],'terminus-2',timeout_sec=120)
                observed+='\n'+await child.get_incremental_output()
                local_history.append(dict(commands=followup['commands'],observed=observed))
            record['final_public_exit_success']=record['public_steps'][-1]['exit_code']==0
            record['observed_action_probe_history']=local_history
            update()
        update(phase='three_branch_public_rollout_complete',valid_comparison=True,
               scope='Same replayed filesystem and idle-shell state; no historical process/network snapshot or whole-task reward.')
    update()
    try:
        await env.start(force_build=False)
        await asyncio.wait_for(body(),timeout=task.config.agent.timeout_sec)
    except BaseException as error:
        update(phase='diagnostic_incomplete',valid_comparison=False,error=type(error).__name__+': '+str(error)[-800:])
        if isinstance(error,asyncio.CancelledError):raise
    finally:
        try:
            await env.stop(delete=True);update(cleanup_complete=True,finished_at=stamp())
        except Exception as error:update(cleanup_complete=False,cleanup_error=type(error).__name__+': '+str(error)[-500:])


async def main():
    from dotenv import load_dotenv
    from loguru import logger
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY'):os.environ.pop(key,None)
    logger.remove();logger.disable('agentbay');logging.basicConfig(level=logging.ERROR)
    protocol=json.loads((ROOT/'artifacts/qwen35_candidate_replay_round94_20261014/protocol.json').read_text())
    OUT.mkdir(exist_ok=False)
    save(OUT/'protocol.json',dict(started_at=stamp(),pid=os.getpid(),cases=[dict(task=s['task'],generation=s['generation'],
        public_probe=s['public_probe']) for s in protocol['cases']],max_parallel_preparation_VMs=2,
        native_reply_cap=96000,original_task_resources=True,original_task_timeouts=True,
        original_hidden_tests_used=False,labels_used_by_model=False,
        proposal='Native reasoned repair from full replayed public history; not an exact RL sampler.',
        rollout='Saved primary, saved proposal, new repair; at most one further generated action per branch when probe fails.',
        limitations=['Five historical diagnostic cases selected before this method, not random or held out.',
                     'Filesystem/shell equivalence does not restore historical process memory or network state.',
                     'Public-probe success can be a prerequisite, not full task completion.',
                     'One sampled continuation is not a calibrated future-success probability.']))
    semaphore=asyncio.Semaphore(2)
    async def admitted(spec):
        async with semaphore:await run_case(spec)
    await asyncio.gather(*(admitted(spec) for spec in protocol['cases']))
    results=[json.loads(p.read_text()) for p in OUT.glob('*/result.json')]
    save(OUT/'summary.json',dict(finished_at=stamp(),cases=results,
        valid_cases=sum(r.get('valid_comparison',False) for r in results),
        all_cleaned=all(r.get('cleanup_complete') for r in results),hidden_benchmark_gain_claim=False))


if __name__=='__main__':asyncio.run(main())
