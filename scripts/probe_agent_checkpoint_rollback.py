"""Probe repeatable filesystem + CRIU rollback in one Docker container."""

import shlex

from agentbay import AgentBay, CreateSessionParams
from dotenv import load_dotenv
from loguru import logger


def main() -> None:
    logger.remove()
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    client = AgentBay()
    result = client.create(CreateSessionParams(
        image_id='imgc-0a8urjagvd7gimsm3',
        labels={'purpose': 'power-agent-rollback-probe'},
    ))
    if not result.success:
        raise RuntimeError(result.error_message)
    session = result.session
    print('session', session.session_id, flush=True)

    def run(command: str, timeout: int = 300000):
        command_result = session.command.execute_command(command, timeout_ms=timeout)
        print(command_result.output, flush=True)
        if not command_result.success:
            raise RuntimeError(command_result.error_message or command_result.output)
        return command_result

    try:
        run(
            'sudo apt-get update -qq >/tmp/probe-install.log 2>&1 && '
            'sudo DEBIAN_FRONTEND=noninteractive apt-get install -y criu docker.io busybox-static '
            '>>/tmp/probe-install.log 2>&1; tail -3 /tmp/probe-install.log'
        )
        config = (
            "import json,pathlib; p=pathlib.Path('/etc/docker/daemon.json'); "
            "d=json.loads(p.read_text()) if p.exists() else {}; "
            "d['experimental']=True; "
            "d['features']={'containerd-snapshotter':False}; "
            "d['storage-driver']='overlay2'; p.write_text(json.dumps(d))"
        )
        run(
            'sudo python3 -c ' + shlex.quote(config)
            + ' && sudo systemctl restart docker && sudo criu check'
        )
        run(
            'sudo tar -C / -c bin/busybox | sudo docker import - checkpoint-probe-image && '
            'sudo docker run -d --privileged --network=host '
            '--security-opt seccomp=unconfined --security-opt apparmor=unconfined '
            '--name checkpoint-target checkpoint-probe-image '
            '/bin/busybox sh -c "echo prefix >/result; echo $$ >/saved-pid; sleep 10000"; '
            'set -eu; driver=$(sudo docker info --format "{{.Driver}}"); '
            'test "$driver" = overlay2; '
            'upper=$(sudo docker inspect -f "{{.GraphDriver.Data.UpperDir}}" checkpoint-target); '
            'case "$upper" in /var/lib/docker/overlay2/*/diff) :;; '
            '*) echo "unsafe upperdir: $upper" >&2; exit 2;; esac; '
            'sudo test -f "$upper/result"; '
            'echo "$upper" | sudo tee /var/lib/power-agent-upperdir-path; '
            'echo "storage-driver=$driver upperdir=$upper"'
        )

        # A checkpoint without --leave-running stops the process tree at one
        # exact state. Save its writable layer while it cannot change.
        run(
            'sudo docker checkpoint create checkpoint-target step1 && '
            'upper=$(sudo cat /var/lib/power-agent-upperdir-path) && '
            'case "$upper" in /var/lib/docker/overlay2/*/diff) :;; *) exit 2;; esac && '
            'sudo mkdir -p /var/lib/power-agent-checkpoints/step1-upper && '
            'sudo cp -a "$upper"/. /var/lib/power-agent-checkpoints/step1-upper/ && '
            'sudo docker start --checkpoint=step1 checkpoint-target'
        )

        restore = (
            'sudo docker stop -t 0 checkpoint-target >/dev/null && '
            'upper=$(sudo cat /var/lib/power-agent-upperdir-path) && '
            'case "$upper" in /var/lib/docker/overlay2/*/diff) :;; *) exit 2;; esac && '
            'sudo find "$upper" -mindepth 1 -maxdepth 1 -exec rm -rf -- {} + && '
            'sudo cp -a /var/lib/power-agent-checkpoints/step1-upper/. "$upper"/ && '
            'sudo docker start --checkpoint=step1 checkpoint-target'
        )

        run(
            'sudo docker exec checkpoint-target /bin/busybox sh -c '
            '"echo mutation-1 >/result; echo transient >/after-checkpoint" && ' + restore
        )
        first = run(
            'sudo docker inspect -f "{{.State.Running}}" checkpoint-target; '
            'sudo docker exec checkpoint-target /bin/busybox cat /result /saved-pid; '
            'sudo docker exec checkpoint-target /bin/busybox sh -c '
            '"test ! -e /after-checkpoint && echo no-transient"; '
            'sudo docker exec checkpoint-target /bin/busybox ps'
        )
        if not first.output.startswith('true\nprefix\n') or 'no-transient' not in first.output:
            raise RuntimeError('First rollback did not restore filesystem and process state')

        run(
            'sudo docker exec checkpoint-target /bin/busybox sh -c '
            '"echo mutation-2 >/result; echo transient-2 >/after-checkpoint" && ' + restore
        )
        second = run(
            'sudo docker inspect -f "{{.State.Running}}" checkpoint-target; '
            'sudo docker exec checkpoint-target /bin/busybox cat /result /saved-pid; '
            'sudo docker exec checkpoint-target /bin/busybox sh -c '
            '"test ! -e /after-checkpoint && echo no-transient"; '
            'sudo docker exec checkpoint-target /bin/busybox ps'
        )
        if not second.output.startswith('true\nprefix\n') or 'no-transient' not in second.output:
            raise RuntimeError('Second rollback did not restore filesystem and process state')
        print('ROLLBACK_PROBE_OK', flush=True)
    finally:
        print('deleted', client.delete(session).success, flush=True)


if __name__ == '__main__':
    main()
