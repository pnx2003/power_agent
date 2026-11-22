"""Keep the completion controller alive while detached official tasks drain."""
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import queue_eight_node_round428 as queue


def main():
    queue.RUN.mkdir(parents=True, exist_ok=True)
    with (queue.RUN / 'supervisor.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        child = None
        stopping = False
        def stop(*_):
            nonlocal stopping
            stopping = True
            if child and child.poll() is None:
                child.terminate()
        signal.signal(signal.SIGTERM, stop)
        while not stopping:
            with (queue.RUN / 'queue.log').open('a') as log:
                try:
                    child = subprocess.Popen([str(queue.tuning.PYTHON), '-u', str(Path(queue.__file__).resolve())],
                        cwd=ROOT, env=queue.tuning.environment(), stdin=subprocess.DEVNULL,
                        stdout=log, stderr=log, start_new_session=True)
                except BlockingIOError:
                    time.sleep(10)
                    continue
            queue.tuning.write(queue.RUN / 'supervisor.json', dict(at=time.time(), pid=os.getpid(), child=child.pid))
            code = child.wait()
            state = queue.tuning.read(queue.RUN / 'status.json')
            if code == 0 and state.get('elapsed_hours', 0) >= 20:
                return
            if not stopping:
                time.sleep(10)


if __name__ == '__main__':
    main()
