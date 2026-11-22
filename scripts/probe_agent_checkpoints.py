"""Probe Docker/CRIU fork semantics in a disposable AgentBay VM."""

import shlex

from agentbay import AgentBay, CreateSessionParams
from dotenv import load_dotenv
from loguru import logger


def main():
    logger.remove()
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    client = AgentBay()
    result = client.create(CreateSessionParams(
        image_id='imgc-0a8urjagvd7gimsm3', labels={'purpose': 'power-agent-fork-probe'}
    ))
    if not result.success:
        raise RuntimeError(result.error_message)
    session = result.session
    print('session', session.session_id, flush=True)

    def run(command, timeout=300000):
        result = session.command.execute_command(command, timeout_ms=timeout)
        print(result.output, flush=True)
        return result

    try:
        run('sudo apt-get update -qq >/tmp/probe-install.log 2>&1 && '
            'sudo DEBIAN_FRONTEND=noninteractive apt-get install -y criu docker.io busybox-static '
            '>>/tmp/probe-install.log 2>&1; tail -3 /tmp/probe-install.log')
        config = "import json,pathlib; p=pathlib.Path('/etc/docker/daemon.json'); d=json.loads(p.read_text()) if p.exists() else {}; d['experimental']=True; d['features']={'containerd-snapshotter':False}; d['storage-driver']='overlay2'; p.write_text(json.dumps(d))"
        run('sudo python3 -c ' + shlex.quote(config) + ' && sudo systemctl restart docker && '
            'sudo docker info --format "driver={{.Driver}} status={{json .DriverStatus}}" && sudo criu check')
        run('sudo tar -C / -c bin/busybox | sudo docker import - checkpoint-probe-image && '
            'sudo docker run -d --privileged --network=host '
            '--security-opt seccomp=unconfined --security-opt apparmor=unconfined '
            '--name checkpoint-parent checkpoint-probe-image '
            '/bin/busybox sh -c "echo prefix >/result; sleep 10000"')
        run('sudo docker checkpoint create checkpoint-parent step1')
        run('sudo docker commit checkpoint-parent checkpoint-probe-step1; '
            'sudo docker start --checkpoint=step1 checkpoint-parent || true; '
            'sudo docker inspect -f "parent-running={{.State.Running}} error={{.State.Error}}" '
            'checkpoint-parent; '
            'sudo docker create --privileged --network=host '
            '--security-opt seccomp=unconfined --security-opt apparmor=unconfined '
            '--name checkpoint-child checkpoint-probe-step1 && '
            'parent=$(sudo docker inspect -f "{{.Id}}" checkpoint-parent) && '
            'child=$(sudo docker inspect -f "{{.Id}}" checkpoint-child) && '
            'sudo mkdir -p /var/lib/docker/containers/$child/checkpoints && '
            'sudo cp -a /var/lib/docker/containers/$parent/checkpoints/step1 '
            '/var/lib/docker/containers/$child/checkpoints/ && '
            'sudo docker start --checkpoint=step1 checkpoint-child')
        verification = run('sudo docker inspect -f "{{.State.Running}}" checkpoint-child; '
            'sudo docker exec checkpoint-child /bin/busybox cat /result; '
            'sudo docker exec checkpoint-child /bin/busybox ps; '
            'sudo docker exec checkpoint-parent /bin/busybox cat /result')
        run('sudo docker inspect -f "parent-running={{.State.Running}} error={{.State.Error}}" '
            'checkpoint-parent')
        run('sudo find /var/lib/docker /run/docker /var/run/docker -type f '
            '\\( -name "restore.log" -o -name "dump.log" \\) -print '
            '-exec tail -80 {} \\; 2>/dev/null; '
            'sudo journalctl -u docker --no-pager -n 80')
        if not verification.output.startswith('true\nprefix\n'):
            raise RuntimeError('Checkpoint child did not resume with the saved prefix result')
    finally:
        print('deleted', client.delete(session).success, flush=True)


if __name__ == '__main__':
    main()
