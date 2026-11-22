"""Sequential, no-actor native proof for the two original short-lived images."""
import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shlex

from dotenv import load_dotenv
from loguru import logger
from harbor.models.task.task import Task
from harbor.models.trial.paths import TrialPaths
from power_agent.skillsbench_interactive_lifetime_environment import SkillsBenchInteractiveLifetimeArchiveEnvironment

ROOT = Path('/cpfs01/pnx/power_agent')
TASKS = tuple(os.environ.get('SKILLS_LIFETIME_NATIVE_TASKS', 'parallel-tfidf-search,setup-fuzzing-py').split(','))
PROOF_SUFFIX = os.environ.get('SKILLS_LIFETIME_NATIVE_SUFFIX', 'interactive_lifetime')


async def probe(name):
    output = ROOT / f'artifacts/skills_{name}_{PROOF_SUFFIX}_native_proof_20261012.json'
    manifest = json.loads((ROOT/'artifacts/v83_skillsbench_launch_20261011.json').read_text())
    cell = next(c for c in manifest['cells'] if c['task'] == name)
    cfg = json.loads(Path(cell['config']).read_text())
    task = Task(ROOT/'artifacts/v83_skillsbench_tasks_20261011'/name)
    original_source = {p: p.read_bytes() for directory in (task.paths.environment_dir, task.paths.tests_dir)
                       for p in directory.rglob('*') if p.is_file()}
    expected = json.loads((ROOT/'artifacts/skills_public_image_cache_20261011'/
                           (name+'-v1.1')/'config.json').read_text())['config']
    report = dict(at=datetime.now(timezone.utc).isoformat(), task=name, phase='preparing_fresh_native_VM',
                  actor_calls=0, model_calls=0, VM_calls=1, proxies_unset=True,
                  original_actor_trial_started=False, benchmark_reward_claim=False, passed=False)

    def save():
        output.write_text(json.dumps(report, indent=2)+'\n')

    def phase(label):
        report['phase'] = label
        report.setdefault('stages', []).append(dict(phase=label, at=datetime.now(timezone.utc).isoformat()))
        save()

    control = 'skills-default-lifetime-control-'+name
    baseline = 'skills-public-fixture-baseline-'+name
    class Observed(SkillsBenchInteractiveLifetimeArchiveEnvironment):
        async def _create_session_with_backoff(self):
            session = await super()._create_session_with_backoff()
            report['native_session_id'] = session.session_id
            phase('fresh_native_VM_allocated')
            return session

        async def _pull_image(self, image):
            phase('transporting_cached_original_public_image')
            await super()._pull_image(image)
            phase('original_public_image_imported')

        async def _run_container(self, image):
            inspection = await self._vm_exec('sudo docker image inspect --format '+
                shlex.quote('{{json .Config}}')+' '+shlex.quote(image), timeout_sec=30)
            actual = json.loads(inspection.stdout)
            keys = ('Cmd', 'Entrypoint', 'WorkingDir')
            report['actual_original_image_command_config'] = {k: actual.get(k) for k in keys}
            report['original_image_command_config_preserved'] = all(actual.get(k) == expected.get(k) for k in keys)
            assert report['original_image_command_config_preserved'] and not actual.get('Entrypoint')
            phase('verifying_original_default_CMD_exit')
            launched = await self._vm_exec('sudo docker run -d --name '+shlex.quote(control)+
                ' --network '+self._container_network_mode()+' -it --restart no '+shlex.quote(image), timeout_sec=30)
            assert launched.return_code == 0
            exited = await self._vm_exec('sudo docker wait '+shlex.quote(control), timeout_sec=60)
            state = await self._vm_exec('sudo docker inspect --format '+
                shlex.quote('{{.State.Running}} {{.State.ExitCode}}')+' '+shlex.quote(control), timeout_sec=30)
            logs = await self._vm_exec('sudo docker logs --tail 15 '+shlex.quote(control), timeout_sec=30)
            report['original_default_command_result'] = dict(wait_return_code=exited.return_code,
                exit_code_output=exited.stdout, state=state.stdout,
                stdout=logs.stdout, stderr=logs.stderr)
            report['original_default_CMD_exits_before_actor'] = (state.stdout or '').startswith('false ')
            assert report['original_default_CMD_exits_before_actor']
            created = await self._vm_exec('sudo docker create --name '+shlex.quote(baseline)+' '+
                shlex.quote(image)+' /bin/bash', timeout_sec=30)
            assert created.return_code == 0
            phase('starting_original_image_with_interactive_CMD')
            await super()._run_container(image)
            phase('interactive_container_running_package_setup_completed')

    paths = TrialPaths(ROOT/f'artifacts/skills_{name}_interactive_lifetime_native_20261012')
    paths.trial_dir.mkdir(parents=True, exist_ok=True)
    env = Observed(environment_dir=task.paths.environment_dir,
        environment_name='skills-short-CMD-native-control-'+name,
        session_id='skills-short-CMD-native-control-'+name+'-20261012',
        trial_paths=paths, task_env_config=task.config.environment, **cfg['environment']['kwargs'])
    save()
    try:
        async with asyncio.timeout(3000):
            await env.start(force_build=False)
            phase('checking_original_public_fixtures_and_tools')
            public = '/root/workspace' if name == 'parallel-tfidf-search' else '/app'
            # A never-started original-image container preserves the public
            # inputs even if its default compile command has side effects.
            directory = '/tmp/skills-lifetime-public-fixture-proof-'+name
            script = 'mkdir -p '+directory+'/original '+directory+'/interactive\n'
            script += 'sudo docker cp '+shlex.quote(baseline+':'+public+'/.')+' '+directory+'/original\n'
            script += 'sudo docker cp '+shlex.quote(env._container_name+':'+public+'/.')+' '+directory+'/interactive\n'
            copied = await env._vm_exec(script, timeout_sec=300)
            assert copied.return_code == 0
            compare = """from pathlib import Path
import json
root=Path(DIRECTORY)
a={p.relative_to(root/'original'):p for p in (root/'original').rglob('*') if p.is_file()}
b={p.relative_to(root/'interactive'):p for p in (root/'interactive').rglob('*') if p.is_file()}
missing=[str(p) for p in set(a)-set(b)]
changed=[str(p) for p in set(a)&set(b) if a[p].read_bytes()!=b[p].read_bytes()]
extra=[str(p) for p in set(b)-set(a)]
print(json.dumps({'original_public_files':len(a),'missing':missing,'changed':changed,'extra':extra,'byte_equal':bool(a) and not(missing or changed or extra)}))
""".replace('DIRECTORY', repr(directory))
            matched = await env._vm_exec('python3 -c '+shlex.quote(compare), timeout_sec=120)
            report['public_fixture_comparison'] = json.loads(matched.stdout)
            tool_command = 'set -e\npython3 --version'
            if name == 'setup-fuzzing-py':
                tool_command += '\nclang --version\nuv --version'
            original_tools = await env._vm_exec('sudo docker run --rm '+
                shlex.quote(task.config.environment.docker_image)+' /bin/bash -lc '+shlex.quote(tool_command), timeout_sec=60)
            interactive_tools = await env.exec(tool_command, timeout_sec=60)
            report['tool_versions'] = dict(original=original_tools.stdout, interactive=interactive_tools.stdout)
            report['original_tool_versions_preserved'] = (original_tools.return_code == interactive_tools.return_code == 0
                                                          and original_tools.stdout == interactive_tools.stdout)
            ready = await env.exec('test -L /verifier && test ! -f /verifier/test_outputs.py && '
                'test ! -f /verifier/test_lib.py && command -v tmux && '
                'test -d /skills && echo ORIGINAL_IMAGE_INTERACTIVE_LIFETIME_READY', timeout_sec=30)
            report['interactive_tools_mapping_and_original_skills_ready'] = (
                ready.return_code == 0 and 'ORIGINAL_IMAGE_INTERACTIVE_LIFETIME_READY' in (ready.stdout or ''))
            report['original_task_source_and_tests_byte_equal'] = all(p.read_bytes() == content for p, content in original_source.items())
            report['passed'] = all((report['original_image_command_config_preserved'],
                report['original_default_CMD_exits_before_actor'], report['public_fixture_comparison']['byte_equal'],
                report['original_tool_versions_preserved'], report['interactive_tools_mapping_and_original_skills_ready'],
                report['original_task_source_and_tests_byte_equal']))
            phase('completed')
    except Exception as error:
        report.update(error_type=type(error).__name__, error_message=re.sub(r'https?://\S+', '[network_endpoint]', str(error))[-1500:])
        phase('native_proof_failed')
    finally:
        try:
            await env.stop(delete=True)
            report['cleanup_complete'] = True
        finally:
            report['ended_at'] = datetime.now(timezone.utc).isoformat()
            save()
    print(json.dumps({k: report.get(k) for k in ('task', 'phase', 'passed', 'cleanup_complete', 'native_session_id')}), flush=True)


async def main():
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for key in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'all_proxy'):
        os.environ.pop(key, None)
    logger.remove()
    logger.disable('agentbay')
    for name in TASKS:
        await probe(name)


if __name__ == '__main__':
    asyncio.run(main())
