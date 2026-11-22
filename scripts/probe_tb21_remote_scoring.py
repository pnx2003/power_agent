"""Recover a saved transfer and test remote grading in a disposable container.

The smoke reward is a transport check, not a Terminal-Bench task result.
"""

import argparse
import asyncio
import base64
import json
import logging
import os
from pathlib import Path
import shlex
import tarfile
import tempfile
from types import SimpleNamespace
import uuid

from dotenv import load_dotenv
from loguru import logger

logger.remove()
from agentbay import AgentBay
from harbor.models.task.task import Task
from harbor.models.trial.paths import TrialPaths
from harbor.trial.single_step import SingleStepTrial
from harbor.verifier.verifier import Verifier
from pnx.agentbay_env import AgentBayEnvironment, AgentBayTransportError

logger.remove()


async def probe(args):
    client = AgentBay()
    lookup = await asyncio.to_thread(client.get, args.session_id)
    if not lookup.success:
        raise RuntimeError('Could not attach to the specified session')
    session = lookup.session
    session.link_url = ''
    session.token = ''
    wire_sizes = []
    run = session.command.run

    def record_wire(*arguments, **kwargs):
        result = run(*arguments, **kwargs)
        wire_sizes.append(len(result.stdout or result.output or ''))
        return result

    session.command.run = record_wire
    args.output.mkdir(parents=True, exist_ok=True)
    environment = object.__new__(AgentBayEnvironment)
    environment._session = session
    environment._shared_vm = False
    environment._durable_exec = True
    environment.logger = logging.getLogger('remote-score-probe')
    report = {'session': args.session_id, 'benchmark_result': False}

    if args.recover_file:
        encoded = args.output / 'recovered-archive.b64'
        print('RECOVERY_STARTED', flush=True)
        await environment._download_vm_file(args.recover_file, encoded)
        archive = args.output / 'caffe-app.tar'
        with encoded.open('rb') as source, archive.open('wb') as target:
            while block := source.read(4 * 1024 * 1024):
                target.write(base64.b64decode(block, validate=True))
        with tarfile.open(archive) as source:
            members = source.getmembers()
            assert any('caffe/' in item.name for item in members)
        report['recovered_tar_bytes'] = archive.stat().st_size
        report['recovered_members'] = len(members)
        print('RECOVERY_OK', json.dumps(report), flush=True)

    with tempfile.TemporaryDirectory(prefix='remote-score-probe-') as directory:
        task_dir = Path(directory)
        (task_dir / 'environment').mkdir()
        (task_dir / 'tests').mkdir()
        (task_dir / 'instruction.md').write_text('Synthetic remote-scoring integration check.\n')
        (task_dir / 'task.toml').write_text(
            'version = "1.0"\n[environment]\ndocker_image = "' + args.image + '"\n'
        )
        (task_dir / 'tests/test.sh').write_text(
            '#!/bin/sh\nset -eu\n'
            'test "$(cat /app/probe-state)" = completed\n'
            'mkdir -p /logs/verifier\nprintf "1\\n" > /logs/verifier/reward.txt\n'
            'printf "remote_state_verified\\n"\n'
        )
        task = Task(task_dir)
        paths = TrialPaths(args.output / 'synthetic-trial')
        paths.trial_dir.mkdir(parents=True, exist_ok=True)
        environment = AgentBayEnvironment(
            environment_dir=task.paths.environment_dir, environment_name='remote-score-probe',
            session_id=args.session_id, trial_paths=paths, task_env_config=task.config.environment,
            shared_vm=False, durable_exec=True, score_before_artifact_collection=True,
            keep_session=True,
        )
        environment._session = session
        environment._client = client
        environment._container_name = 'harbor-score-probe-' + uuid.uuid4().hex[:12]
        environment._dockerfile_workdir = '/app'
        result = await environment._vm_exec(
            f'sudo docker run -d --name {shlex.quote(environment._container_name)} '
            f'--entrypoint /bin/sh {shlex.quote(args.image)} -c "sleep infinity"'
        )
        if result.return_code:
            raise RuntimeError('Could not create the disposable probe container')
        order = []
        trial = SimpleNamespace(
            agent_environment=environment, task=task, paths=paths, logger=environment.logger,
            result=SimpleNamespace(verifier_result=None),
        )
        trial.result.model_dump_json = lambda **_: json.dumps({
            'verifier_result': trial.result.verifier_result.model_dump()
        })

        async def agent():
            result = await environment.exec(
                'mkdir -p /app /logs/verifier; printf completed > /app/probe-state; '
                'dd if=/dev/zero of=/app/probe-data bs=1048576 count=2 status=none'
            )
            assert result.return_code == 0
            order.append('agent')

        async def logs():
            order.append('logs')

        async def verify():
            verifier = Verifier(task=task, trial_paths=paths, environment=environment)
            trial.result.verifier_result = await verifier.verify()
            assert trial.result.verifier_result.rewards == {'reward': 1.0}
            order.append('score')

        async def collect(**kwargs):
            assert json.loads(paths.result_path.read_text())['verifier_result']['rewards']['reward'] == 1
            await environment.download_file('/app/probe-data', args.output / 'probe-data')
            assert (args.output / 'probe-data').stat().st_size == 2 * 1024 * 1024
            order.append('artifact')

        async def stop():
            await environment.stop(delete=True)
            order.append('stop')

        trial._run_agent = agent
        trial._upload_agent_logs = logs
        trial._run_verifier = verify
        trial._collect_artifacts = collect
        trial._stop_agent_environment = stop
        try:
            await SingleStepTrial._run(trial)
            assert order == ['agent', 'logs', 'score', 'artifact', 'stop']
            report.update(order=order, wire_responses=len(wire_sizes), max_wire_chars=max(wire_sizes))
            assert report['max_wire_chars'] < 500000
            print('REMOTE_SCORING_OK', json.dumps(report), flush=True)
        finally:
            environment._keep_session = True
            await environment.stop(delete=True)

        if args.delete_after_success:
            environment._keep_session = False
            environment._session = session
            # Exercise the original failure path while the real delete API runs.
            environment._container_name = 'already-removed-probe-container'

            async def lost_cleanup_response(*arguments, **kwargs):
                raise AgentBayTransportError('injected cleanup response loss')

            environment._vm_exec = lost_cleanup_response
            await environment.stop(delete=True)
            report['session_deleted_despite_container_error'] = True
            print('SESSION_DELETED', args.session_id, flush=True)
        (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session-id', required=True)
    parser.add_argument('--recover-file')
    parser.add_argument('--image', default='alexgshaw/caffe-cifar-10:20260403')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--delete-after-success', action='store_true')
    args = parser.parse_args()
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    os.environ['NO_PROXY'] = os.environ.get('NO_PROXY', '') + ',agentbay.cn-hangzhou.aliyuncs.com'
    os.environ['no_proxy'] = os.environ['NO_PROXY']
    asyncio.run(probe(args))


if __name__ == '__main__':
    main()
