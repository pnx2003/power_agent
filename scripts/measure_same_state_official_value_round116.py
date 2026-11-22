"""One benchmark-graded same-state diagnostic, beyond exit-status proxies.

All three action branches finish before any original verifier is uploaded.
Neither verifier output nor official reward enters any model call.
"""
import asyncio
from datetime import datetime,timezone
import json
import logging
import os
from pathlib import Path,PurePosixPath
import re
import shlex
import sys

ROOT=Path('/cpfs01/pnx/power_agent')
sys.path[:0]=[str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
from scripts.execute_historical_repair_rollouts_round111 import generate,save
OUT=ROOT/'artifacts/same_state_official_value_round116_20261015'
PUBLIC_PROBE="""python3 - <<'PY'
import json, pathlib
p=pathlib.Path('/app/recover.json')
if p.exists():
 rows=json.loads(p.read_text())
 assert isinstance(rows,list)
 assert all(isinstance(r,dict) and isinstance(r.get('word'),str) and isinstance(r.get('value'),(int,float)) for r in rows)
 print(json.dumps(rows,ensure_ascii=False))
 print('PUBLIC_FORMAT_OK rows=',len(rows))
else:
 print('Requested JSON artifact is not yet present')
PY"""


async def main():
    from dotenv import load_dotenv
    from loguru import logger
    from harbor.models.task.task import Task
    from harbor.models.trial.paths import TrialPaths
    from harbor.verifier.verifier import Verifier
    from power_agent.artifact_session import ArtifactTmuxSession
    from research.agents.public_prefix_branch_smc_20260830 import AgentBayBranchEnvironmentView
    from scripts.tb21_classic_store_recovery_round89 import ClassicStoreEnvironment
    from scripts import shared_endpoint_actor_reservations as reservations
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for k in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY'):os.environ.pop(k,None)
    logger.remove();logger.disable('agentbay');logging.basicConfig(level=logging.ERROR)
    cached_source=OUT.with_name(OUT.name+'_fenced_action_attempt')
    if cached_source.exists():
        from scripts import execute_historical_repair_rollouts_round111 as native
        native.CACHED_GENERATIONS=cached_source
    # Existing processes retain their stricter eight-slot admission. This
    # diagnostic may occupy one extra slot; the unchanged backend supports 12.
    reservations.CAP=9
    with reservations.locked_registry() as registry:
        registry['cap_per_endpoint']=9
        registry['temporary_extra_slot']='round116 official-value diagnostic; existing workers remain capped at eight'
    OUT.mkdir(exist_ok=False)
    audit=json.loads((ROOT/'artifacts/qwen35_trajectory_final_round90_20261015.json').read_text())
    pair=next(p for p in audit['pairs'] if p['task']=='sqlite-db-truncate')
    event=next(e for e in audit['MH_events'] if e['task']==pair['task'] and e['generation']==12)
    prefix=[s for s in pair['method_action_trace'] if s['sample_id']<12]
    config=json.loads((Path(pair['method_outcome']).parent/'config.json').read_text())
    task=Task(Path(config['task']['path']));instruction=(Path(config['task']['path'])/'instruction.md').read_text()
    state=dict(pid=os.getpid(),phase='starting_original_image',started_at=datetime.now(timezone.utc).isoformat(),
        task=pair['task'],generation=12,prefix_batches=0,branches=[],model_calls_before_grading=True,
        all_branches_stopped_before_verifier=False,official_verifier_rewards=[],
        original_agent_timeout=task.config.agent.timeout_sec,original_verifier_timeout=task.config.verifier.timeout_sec)
    def update(**kw):state.update(kw);save(OUT/'result.json',state)
    save(OUT/'protocol.json',dict(registered_at=state['started_at'],task=pair['task'],generation=12,
        selected_after='Known SQLite final-data mismatch; retrospective mechanism diagnosis, not random/held-out.',
        branches=['saved_primary','saved_proposal','new_reasoned_repair'],same_replayed_parent_snapshot=True,
        continuation='One generated continuation per branch from its public execution history; same diagnostic policy.',
        native_reply_cap=96000,official_grades_used_by_model=False,hidden_tests_uploaded_only_after_all_model_calls=True,
        public_probe=PUBLIC_PROBE,original_image_and_CPU_memory=True,
        per_verifier_uses_original_task_timeout=True,
        overall_diagnostic_wall_cap='original_agent_timeout + 3 * original_verifier_timeout; no separate agent-phase cap',
        shared_admission_cap=9,existing_workers_admission_cap=8,backend_max_running_requests=12,
        question='Do old B, public format checks, and original task reward agree at the same recovered public state?',
        limits=['One trajectory per action, not an expected-Q estimate or statistical method improvement.',
                'Historical process/network state not restored; this task uses a deterministic file fixture.',
                'The new proposal changes its prompting distribution; no exact MH/Gibbs claim.']))
    env=ClassicStoreEnvironment(environment_dir=task.paths.environment_dir,
        environment_name='same-state-value-r116-sqlite',session_id='same-state-value-r116-sqlite',
        trial_paths=TrialPaths(OUT),task_env_config=task.config.environment,**config['environment']['kwargs'])
    def terminal(environment):
        return ArtifactTmuxSession(session_name='terminus-2',environment=environment,
            logging_path=PurePosixPath('/logs/agent/same-state-value.pane'),
            local_asciinema_recording_path=None,remote_asciinema_recording_path=None,
            pane_width=160,pane_height=40,user=env.default_user)
    async def execute(session,commands):
        for c in commands:await session.send_keys(c['keystrokes'],block=False,min_timeout_sec=c['duration'])
        return await session.get_incremental_output()
    async def body():
        root_session=terminal(env);await root_session.start();history=[]
        for sample in prefix:
            # Native thought took time in the original run. Replaying keystrokes
            # back-to-back can queue them inside an unfinished apt invocation.
            # This SQLite prefix has no intended long-running foreground job.
            await env._wait_for_idle_tmux_tree(env._container_name,'terminus-2',timeout_sec=task.config.agent.timeout_sec)
            output=await execute(root_session,sample['commands']);history.append(dict(commands=sample['commands'],observed=output))
            await env._wait_for_idle_tmux_tree(env._container_name,'terminus-2',timeout_sec=task.config.agent.timeout_sec)
            history[-1]['observed']+='\n'+await root_session.get_incremental_output()
            update(phase='replaying_public_prefix',prefix_batches=len(history))
        before=await env.exec('python3 -c "from pathlib import Path; p=Path(\'/app/trunc.db\'); print(p.stat().st_size)"',timeout_sec=30)
        if before.return_code or before.stdout.strip()!='4096':
            raise RuntimeError('Original public SQLite file fixture did not reproduce')
        pattern=r'testword\d\d: offset=\d+, val_byte=[0-9a-f]+ \(\d+\)'
        original_witness=set(re.findall(pattern,prefix[-1]['public_output_excerpt']))
        replay_witness=set(re.findall(pattern,history[-1]['observed']))
        if not original_witness or not original_witness.issubset(replay_witness):
            raise RuntimeError('Replayed prefix did not reproduce the recorded public byte observations')
        update(public_prefix_witness_verified=True,verified_public_lines=len(original_witness))
        save(OUT/'public-prefix.json',dict(instruction=instruction,history=history,fixture_size=4096))
        branches=await env.create_branch_set(3,idle_tmux_session='terminus-2')
        update(phase='generating_new_repair')
        new=await generate(instruction,history,OUT,'new_repair')
        if not new['valid_action']:raise RuntimeError('New repair did not return a complete executable command batch')
        roles=['saved_primary','saved_proposal','new_reasoned_repair']
        actions=[event['primary']['commands'],event['proposal']['commands'],new['commands']]
        for index,(role,commands) in enumerate(zip(roles,actions)):
            view=AgentBayBranchEnvironmentView(env,branches,index)
            await view.exec('rm -rf /tmp/tmux-*',user='root',timeout_sec=30)
            session=terminal(view);await session.start()
            await session.send_keys('cd -- '+shlex.quote(branches.canonical_shell_state.cwd)+'\n',min_timeout_sec=.5)
            await env.require_branch_shell_state_equivalent(branches,index,'terminus-2')
            observed=await execute(session,commands)
            await env._wait_for_idle_tmux_tree(branches.branch_containers[index],'terminus-2',timeout_sec=120)
            observed+='\n'+await session.get_incremental_output()
            probe=await view.exec(PUBLIC_PROBE,timeout_sec=120)
            local_history=history+[dict(commands=commands,observed=observed),
                dict(public_format_probe=PUBLIC_PROBE,stdout=probe.stdout,stderr=probe.stderr,exit_code=probe.return_code)]
            record=dict(role=role,canonical_shell_equivalent=True,public_before_continuation=local_history[-1])
            state['branches'].append(record);update(phase='continuing_'+role)
            followup=await generate(instruction,local_history,OUT,role+'_continuation')
            record['continuation_valid']=followup['valid_action']
            if followup['valid_action']:
                observed=await execute(session,followup['commands'])
                await env._wait_for_idle_tmux_tree(branches.branch_containers[index],'terminus-2',timeout_sec=120)
                observed+='\n'+await session.get_incremental_output()
                record['continuation_public_output']=observed
            probe=await view.exec(PUBLIC_PROBE,timeout_sec=120)
            record['public_after_continuation']=dict(stdout=probe.stdout,stderr=probe.stderr,exit_code=probe.return_code)
            update()
        update(phase='all_model_calls_complete',all_branches_stopped_before_verifier=True)
        # Use the actual BaseEnvironment transfer and verifier implementation;
        # the lightweight shell-only branch view cannot upload verifier files.
        original_container,original_paths=env._container_name,env.trial_paths
        try:
            for index,role in enumerate(roles):
                paths=TrialPaths(OUT/'grades'/role);paths.mkdir()
                env._container_name=branches.branch_containers[index];env.trial_paths=paths
                await env.exec('mkdir -p /logs/verifier; rm -f /logs/verifier/reward.txt /logs/verifier/reward.json',user='root',timeout_sec=30)
                update(phase='offline_grading_'+role)
                with env.with_default_user(task.config.verifier.user):
                    grade=await asyncio.wait_for(Verifier(task=task,trial_paths=paths,environment=env).verify(),
                                                 timeout=task.config.verifier.timeout_sec)
                state['official_verifier_rewards'].append(dict(role=role,rewards=grade.rewards,
                    verifier_stdout_exists=paths.test_stdout_path.exists(),all_model_calls_already_stopped=True))
                update()
        finally:env._container_name=original_container;env.trial_paths=original_paths
        update(phase='official_same_state_diagnostic_complete',valid_comparison=True)
    update()
    try:
        await env.start(force_build=False)
        await asyncio.wait_for(body(),timeout=task.config.agent.timeout_sec+3*task.config.verifier.timeout_sec)
    except BaseException as error:
        update(phase='incomplete',valid_comparison=False,error=type(error).__name__+': '+str(error)[-1000:])
        if isinstance(error,asyncio.CancelledError):raise
    finally:
        try:await env.stop(delete=True);update(cleanup_complete=True,finished_at=datetime.now(timezone.utc).isoformat())
        except Exception as error:update(cleanup_complete=False,cleanup_error=type(error).__name__+': '+str(error)[-500:])
        with reservations.locked_registry() as registry:
            registry['cap_per_endpoint']=8
            registry.pop('temporary_extra_slot',None)


if __name__=='__main__':asyncio.run(main())
