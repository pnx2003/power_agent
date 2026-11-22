"""Check large-script transport in one disposable AgentBay session."""

import asyncio
import base64
import json
import logging

from agentbay import AgentBay, CreateSessionParams
from agentbay._common.params.lifecycle_policy import LifecyclePolicy
from pnx.agentbay_env import AgentBayEnvironment, DEFAULT_IMAGE_ID, DEFAULT_POLICY_ID


async def probe(session):
    environment = object.__new__(AgentBayEnvironment)
    environment._session = session
    environment._shared_vm = False
    environment._durable_exec = True
    environment.logger = logging.getLogger('v27-transport-probe')
    literal = "quotes '\" literal $(false) and `false` 中文\n" * 5000
    command = f"python3 - <<'PY'\ntext = {literal!r}\nassert len(text) == {len(literal)}\nprint('LONG_SCRIPT_OK')\nPY"
    result = await environment._vm_exec(command, timeout_sec=60)
    assert result.return_code == 0 and result.stdout.strip() == 'LONG_SCRIPT_OK', 'Large script transfer failed'
    print('V27_LONG_SCRIPT_OK bytes=' + str(len(command.encode())), flush=True)

    wrapped = environment._durable_exec_command(
        "printf 'once\\n' >> /tmp/v27-probe-count; printf done; exit 7",
        '/tmp/v27-probe-invocation', 30)
    for _ in range(2):
        response = await asyncio.to_thread(session.command.run, wrapped, timeout_ms=45000)
        data = json.loads(response.stdout or response.output)
        assert data['return_code'] == 7 and base64.b64decode(data['stdout']) == b'done'
    result = await environment._vm_exec('cat /tmp/v27-probe-count', timeout_sec=30)
    assert result.stdout == 'once\n', 'Duplicate request executed the command twice'
    print('V27_EXACTLY_ONCE_OK', flush=True)


def main():
    client = AgentBay()
    result = client.create(CreateSessionParams(
        image_id=DEFAULT_IMAGE_ID, policy_id=DEFAULT_POLICY_ID,
        lifecycle_policy=LifecyclePolicy(idle_release_timeout=10, max_runtime=180)))
    if not result.session:
        raise RuntimeError('Could not create transport probe session')
    print('V27_PROBE_SESSION ' + result.session.session_id, flush=True)
    try:
        asyncio.run(probe(result.session))
    finally:
        deleted = client.delete(result.session)
        print('V27_PROBE_DELETED ' + str(deleted.success), flush=True)
        if not deleted.success:
            raise RuntimeError('Probe session cleanup failed')


if __name__ == '__main__':
    main()
