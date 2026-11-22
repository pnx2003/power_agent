"""Exercise response-loss recovery in a disposable VM, without a benchmark task."""

import asyncio
import argparse
import base64
import json
import logging

from agentbay import AgentBay, CreateSessionParams
from agentbay._common.params.lifecycle_policy import LifecyclePolicy
from pnx.agentbay_env import AgentBayEnvironment, DEFAULT_IMAGE_ID, DEFAULT_POLICY_ID


async def probe(session, *, bullseye_index=False):
    environment = object.__new__(AgentBayEnvironment)
    environment._session = session
    environment._shared_vm = False
    environment._durable_exec = True
    environment.logger = logging.getLogger('durable-probe')
    result = await environment._vm_exec('printf ready', timeout_sec=600)
    assert result.return_code == 0 and result.stdout == 'ready', result
    wrapped = environment._durable_exec_command(
        "printf 'once\\n' >> /tmp/durable-probe-count; printf 'answer\\n'; printf 'diagnostic\\n' >&2; exit 7",
        '/tmp/durable-probe-invocation', 30,
    )
    for _ in range(2):
        result = await asyncio.to_thread(session.command.run, wrapped, timeout_ms=45000)
        assert result.exit_code == 0, result.exit_code
        data = json.loads(result.stdout or result.output)
        assert data['return_code'] == 7
        assert base64.b64decode(data['stdout']) == b'answer\n'
        assert base64.b64decode(data['stderr']) == b'diagnostic\n'
    result = await environment._vm_exec('cat /tmp/durable-probe-count', timeout_sec=30)
    assert result.stdout == 'once\n', result
    print('PROBE_OK ' + json.dumps(dict(repeated_requests=2,command_executions=1,
                                      stdout_stderr_and_exit_preserved=True)), flush=True)
    if bullseye_index:
        for scheme in ('http', 'https'):
            url = f'{scheme}://snapshot.debian.org/archive/debian-security/20260901T000000Z/dists/bullseye-security/Release'
            result = await environment._vm_exec(f'curl -sSI --max-time 20 {url}', timeout_sec=30)
            print('SNAPSHOT_NETWORK ' + json.dumps(dict(scheme=scheme, code=result.return_code,
                                                       headers=(result.stdout or '')[:600])), flush=True)
        environment._container_name = 'harbor-bullseye-index-probe'
        environment._docker_installed = False
        environment._registry_mirror = 'https://docker.1panel.live'
        environment._allow_eol_bullseye = True

        async def no_uv_injection():
            pass

        environment._inject_uv_binary = no_uv_injection
        await environment._ensure_docker()
        result = await environment._vm_exec('sudo docker pull debian:bullseye-slim', timeout_sec=600)
        assert result.return_code == 0, 'Could not pull probe image'
        result = await environment._vm_exec(
            'sudo docker run -d --name harbor-bullseye-index-probe debian:bullseye-slim sleep infinity')
        assert result.return_code == 0, 'Could not start probe container'
        await environment._configure_container_package_mirrors()
        result = await environment._vm_exec(
            'sudo docker exec harbor-bullseye-index-probe '
            'apt-get update -o Acquire::Retries=3', timeout_sec=240)
        assert result.return_code == 0, 'Bullseye index still fails after package setup'
        print('BULLSEYE_INDEX_OK signed_index_and_packages_available=True', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bullseye-index', action='store_true')
    args = parser.parse_args()
    client = AgentBay()
    result = client.create(CreateSessionParams(
        image_id=DEFAULT_IMAGE_ID, policy_id=DEFAULT_POLICY_ID,
        lifecycle_policy=LifecyclePolicy(idle_release_timeout=10, max_runtime=180),
    ))
    if not result.session:
        raise RuntimeError('Probe session creation failed')
    session = result.session
    session.link_url = ''
    session.token = ''
    print('PROBE_SESSION ' + session.session_id, flush=True)
    try:
        asyncio.run(probe(session, bullseye_index=args.bullseye_index))
    finally:
        deleted = client.delete(session)
        print('PROBE_DELETED ' + str(deleted.success), flush=True)
        if not deleted.success:
            raise RuntimeError('Probe session deletion failed')


if __name__ == '__main__':
    main()
