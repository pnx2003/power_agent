"""VM bench launcher: build the unchanged task environment before official eval.

The official CLI receives its original argv, time budgets, skills and scorer.
Only the image build cache is prepared, without running an agent or verifier.
"""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

BENCH = Path('/tmp/skillsbench-official/env/bin/bench-original425')
ROOT = Path('/tmp/skillsbench-official')


def task_environment(argv):
    if argv[:2] != ['eval', 'run'] or '--tasks-dir' not in argv:
        return None
    task = Path(argv[argv.index('--tasks-dir') + 1])
    environment = task / 'environment'
    return environment if (environment / 'Dockerfile').is_file() else None


def prewarm(environment, root=ROOT):
    root.mkdir(parents=True, exist_ok=True)
    name = environment.parent.name
    with (root / 'prewarm425.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        image = 'local/skillsbench-prepared425-' + name + ':latest'
        if subprocess.run(['docker', 'image', 'inspect', image], stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL).returncode == 0:
            print('[environment-prewarm525] reusing completed task image: ' + name, flush=True)
            return 0
        directory = root / 'persistent-build525' / name
        directory.mkdir(parents=True, exist_ok=True)
        # A host-side retry may outlive its build wait. Keep that one build
        # alive and attach the next retry to it instead of discarding progress.
        with (directory / 'worker.lock').open('a') as worker_lock:
            try:
                fcntl.flock(worker_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                child = None
            else:
                (directory / 'result.json').unlink(missing_ok=True)
                with (directory / 'build.log').open('a') as log:
                    child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                        '--prepare-worker525', str(environment), str(root)],
                        stdout=log, stderr=log, stdin=subprocess.DEVNULL,
                        start_new_session=True, pass_fds=(worker_lock.fileno(),lock.fileno()))
                (directory / 'worker_pid').write_text(str(child.pid))
                # The worker inherits this open file description and its lock.
        started = time.time()
        while time.time() - started < 1800:
            result_file = directory / 'result.json'
            if result_file.exists():
                result = json.loads(result_file.read_text())
                if child is not None:
                    child.wait()
                print('[environment-prewarm525] ' + json.dumps(result), flush=True)
                return result['return_code']
            if child is not None and child.poll() is not None:
                child.wait()
                return 75
            print('[environment-prewarm525] persistent build active: ' + name +
                  '; elapsed=' + str(round(time.time() - started)) + 's', flush=True)
            time.sleep(30)
        print('[environment-prewarm525] build continues; next attempt will attach', flush=True)
        return 75


def build_worker(environment, root):
    name = environment.parent.name
    directory = root / 'persistent-build525' / name
    started = time.time()
    command = ['docker', 'build', '--progress=plain', '-t',
               'local/skillsbench-prepared425-' + name + ':latest', str(environment)]
    child = subprocess.Popen(command)
    try:
        code = child.wait(timeout=10800)
    except subprocess.TimeoutExpired:
        child.terminate()
        try:
            child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
        code = 75
    result = dict(task=name, started_at=started, finished_at=time.time(),
                  elapsed_sec=time.time()-started, return_code=code,
                  official_eval_started=False, persistent_build=True)
    temporary = directory / 'result.tmp'
    temporary.write_text(json.dumps(result)); temporary.replace(directory / 'result.json')
    return code


def main():
    argv = sys.argv[1:]
    if argv and argv[0] == '--prepare-worker525':
        return build_worker(Path(argv[1]), Path(argv[2]))
    environment = task_environment(argv)
    if environment is not None:
        status = prewarm(environment)
        if status:
            print('[environment-prewarm425] environment not ready; official eval was not started', flush=True)
            return status
    os.execv(str(BENCH), [str(BENCH), *argv])


if __name__ == '__main__':
    sys.exit(main())
