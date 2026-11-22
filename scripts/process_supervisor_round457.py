"""Own one experiment service, reap orphan descendants, and clean up on stop."""
import argparse
import ctypes
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time


def processes():
    rows = {}
    for path in Path('/proc').glob('[0-9]*/stat'):
        try:
            fields = path.read_text().rsplit(')', 1)[1].split()
            rows[int(path.parent.name)] = (int(fields[1]), fields[0], int(fields[17]))
        except (FileNotFoundError, ProcessLookupError):
            continue
    return rows


def descendants(rows, owner):
    owned = {owner}
    while True:
        found = {pid for pid, (parent, _, _) in rows.items() if parent in owned}
        if found <= owned:
            return owned - {owner}
        owned.update(found)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--state', type=Path, required=True)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[0] == '--' else args.command
    args.state.parent.mkdir(parents=True, exist_ok=True)
    lock = args.state.with_suffix('.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    # Linux reparents orphaned grandchildren here rather than leaving them to
    # the notebook/container init. Never reap another service's children.
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0):
        raise OSError(ctypes.get_errno(), 'PR_SET_CHILD_SUBREAPER')
    stopping = False
    def stop(*_):
        nonlocal stopping
        stopping = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    child = subprocess.Popen(command, start_new_session=True)
    reaped = 0
    try:
        while not stopping:
            rows = processes()
            owned = descendants(rows, os.getpid())
            for pid in owned:
                if pid != child.pid and rows[pid][0] == os.getpid() and rows[pid][1] == 'Z':
                    os.waitpid(pid, os.WNOHANG)
                    reaped += 1
            code = child.poll()
            value = dict(at=time.time(), host=os.uname().nodename, supervisor_pid=os.getpid(),
                child_pid=child.pid, exit_code=code, descendants=len(owned),
                threads=sum(rows[pid][2] for pid in owned), orphans_reaped=reaped)
            temporary = args.state.with_suffix('.tmp')
            temporary.write_text(json.dumps(value, indent=2)+'\n')
            temporary.replace(args.state)
            if code is not None:
                break
            time.sleep(2)
    finally:
        # Includes descendants that started their own session. Restrict all
        # signals to the supervisor's current process tree.
        for sig, seconds in [(signal.SIGTERM, 20), (signal.SIGKILL, 5)]:
            deadline = time.monotonic() + seconds
            while True:
                rows = processes()
                owned = descendants(rows, os.getpid())
                if not owned:
                    break
                for pid in owned:
                    try:
                        if rows[pid][0] == os.getpid() and rows[pid][1] == 'Z':
                            os.waitpid(pid, os.WNOHANG)
                        elif rows[pid][1] != 'Z':
                            os.kill(pid, sig)
                    except ProcessLookupError:
                        pass
                child.poll()
                if time.monotonic() >= deadline:
                    break
                time.sleep(.1)
        child.wait()
    return child.returncode if not stopping else 0


if __name__ == '__main__':
    raise SystemExit(main())
