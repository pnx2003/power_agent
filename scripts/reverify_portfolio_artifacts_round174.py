"""Counterbalanced official rechecks of two frozen outputs; zero model calls."""
import asyncio
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path, PurePosixPath
import sys

ROOT = Path('/cpfs01/pnx/power_agent')
sys.path[:0] = [str(ROOT), '/cpfs01/pnx/terminal-bench-2-1']
from scripts.tb21_grounded_repair_round73 import write

ART = ROOT / 'artifacts'
DEST = ART / 'portfolio_fixed_artifact_reverification_round174_20261016'


async def main():
    from dotenv import load_dotenv
    from loguru import logger
    from harbor.agents.terminus_2.terminus_json_plain_parser import TerminusJSONPlainParser
    from harbor.models.task.task import Task
    from harbor.models.trial.paths import TrialPaths
    from harbor.verifier.verifier import Verifier
    from power_agent.artifact_session import ArtifactTmuxSession
    from power_agent.execution_archive_environment_round126 import ExecutionArchiveEnvironment
    from research.agents.public_prefix_branch_smc_20260830 import AgentBayBranchEnvironmentView
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for key in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy']:
        os.environ.pop(key, None)
    logger.remove()
    logger.disable('agentbay')
    logging.basicConfig(level=logging.ERROR)
    DEST.mkdir(exist_ok=False)
    manifest = json.loads((ART / 'tb21_manifest_qwen35_two_endpoint_sampling_round162_20261016.json').read_text())
    parser = TerminusJSONPlainParser()
    frozen = []
    for arm in ['native_stats','code_recipe']:
        row = next(r for r in manifest['rows'] if r['task'] == 'portfolio-optimization' and r['arm'] == arm)
        path = Path(row['outcome'])
        batches = []
        for line in (path.parent / 'agent/cumulative_mcmc_events.jsonl').open():
            event = json.loads(line)
            if event.get('event') != 'sample':
                continue
            parsed = parser.parse_response(event['response'])
            if parsed.error:
                raise ValueError('Cannot silently repair the saved command sequence: '+parsed.error)
            batches.append(dict(sample_id=event['sample_id'], commands=[dict(keystrokes=c.keystrokes,duration=c.duration) for c in parsed.commands]))
        frozen.append(dict(arm=arm, source_outcome=str(path), batches=batches))
    config = json.loads((Path(frozen[0]['source_outcome']).parent / 'config.json').read_text())
    task = Task(Path(config['task']['path']))
    order = ['native_stats','code_recipe','code_recipe','native_stats']
    protocol = dict(registered_at=datetime.now(timezone.utc).isoformat(), task='portfolio-optimization',
        frozen_actions=frozen, grading_order=order, same_fresh_VM=True,
        original_image=task.config.environment.docker_image,
        original_cpu=task.config.environment.cpus, original_memory_mb=task.config.environment.memory_mb,
        model_calls=0, generated_or_repaired_actions=0, original_scores_modified=False,
        purpose='Retrospective timing-noise diagnostic after native failed at1.1661x/1.1977x against1.2x threshold.',
        replay='Verbatim published commands, with foreground idle waits; filesystem outputs reconstructed, historical process/network timing not recreated.',
        scope='Four evaluations of two fixed outputs, not new independent tasks or fresh policy rollouts. No result is fed to active samplers.')
    write(DEST / 'protocol.json', protocol)
    state = dict(pid=os.getpid(),phase='starting_original_environment',model_calls=0,
                 grades=[],replayed=[],cleanup_complete=False)
    def update(**kw):
        state.update(kw,at=datetime.now(timezone.utc).isoformat())
        write(DEST / 'result.json', state)
    paths = TrialPaths(DEST)
    paths.mkdir()
    env = ExecutionArchiveEnvironment(environment_dir=task.paths.environment_dir,
        environment_name='portfolio-fixed-artifacts-round174',session_id='portfolio-fixed-artifacts-round174',
        trial_paths=paths,task_env_config=task.config.environment,**config['environment']['kwargs'])
    def terminal(view):
        return ArtifactTmuxSession(session_name='terminus-2',environment=view,
            logging_path=PurePosixPath('/logs/agent/portfolio-replay.pane'),local_asciinema_recording_path=None,
            remote_asciinema_recording_path=None,pane_width=160,pane_height=40,user=env.default_user)
    async def body():
        root = terminal(env)
        await root.start()
        branches = await env.create_branch_set(2,idle_tmux_session='terminus-2')
        for index, artifact in enumerate(frozen):
            view = AgentBayBranchEnvironmentView(env,branches,index)
            await view.exec('rm -rf /tmp/tmux-*',user='root',timeout_sec=30)
            session = terminal(view)
            await session.start()
            await session.send_keys('cd /app\n',min_timeout_sec=.5)
            await env.require_branch_shell_state_equivalent(branches,index,'terminus-2')
            history = []
            for batch in artifact['batches']:
                for command in batch['commands']:
                    if command['keystrokes']:
                        await session.send_keys(command['keystrokes'],block=False,min_timeout_sec=command['duration'])
                    await env._wait_for_idle_tmux_tree(branches.branch_containers[index],'terminus-2',timeout_sec=task.config.agent.timeout_sec)
                history.append(dict(sample_id=batch['sample_id'],observed=await session.get_incremental_output()))
                update(phase='replaying_'+artifact['arm'],last_sample=batch['sample_id'])
            write(DEST / ('public-replay-'+artifact['arm']+'.json'), history)
            state['replayed'].append(artifact['arm'])
            update()
        original_container, original_paths = env._container_name, env.trial_paths
        try:
            for run, arm in enumerate(order):
                index = next(i for i,f in enumerate(frozen) if f['arm'] == arm)
                grade_paths = TrialPaths(DEST / 'grades' / f'{run+1}-{arm}')
                grade_paths.mkdir()
                env._container_name = branches.branch_containers[index]
                env.trial_paths = grade_paths
                await env.exec('mkdir -p /logs/verifier; rm -f /logs/verifier/reward.txt /logs/verifier/reward.json',user='root',timeout_sec=30)
                update(phase='grading_'+str(run+1)+'_'+arm)
                with env.with_default_user(task.config.verifier.user):
                    grade = await asyncio.wait_for(Verifier(task=task,trial_paths=grade_paths,environment=env).verify(),
                                                   timeout=task.config.verifier.timeout_sec)
                state['grades'].append(dict(run=run+1,arm=arm,rewards=grade.rewards,
                    stdout=str(grade_paths.test_stdout_path),stdout_exists=grade_paths.test_stdout_path.exists()))
                update()
        finally:
            env._container_name,env.trial_paths = original_container,original_paths
        update(phase='fixed_artifact_diagnostic_complete',valid_diagnostic=True)
    update()
    try:
        await env.start(force_build=False)
        await asyncio.wait_for(body(),timeout=2*task.config.agent.timeout_sec+4*task.config.verifier.timeout_sec)
    except BaseException as error:
        update(phase='incomplete',valid_diagnostic=False,error=repr(error))
        if isinstance(error,asyncio.CancelledError):
            raise
    finally:
        try:
            await env.stop(delete=True)
            update(cleanup_complete=True)
        except Exception as error:
            update(cleanup_error=repr(error))


if __name__ == '__main__':
    asyncio.run(main())
