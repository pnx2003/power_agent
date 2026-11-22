"""Leave room for diagnostics by pausing new experiment groups under pressure."""
import os
from pathlib import Path
import time

_sampled = 0
_allowed = True


def admission_allowed():
    global _sampled, _allowed
    if time.monotonic() - _sampled < 5:
        return _allowed
    threads = 0
    zombies = 0
    owned = None
    root = os.environ.get('POWER_ADMISSION_ROOT_PID')
    if root:
        from scripts.process_supervisor_round457 import processes, descendants
        rows = processes()
        owned = descendants(rows, int(root)) | {int(root)}
    for path in Path('/proc').glob('[0-9]*/status'):
        if owned is not None and int(path.parent.name) not in owned:
            continue
        try:
            for line in path.read_text().splitlines():
                if line.startswith('Threads:'):
                    threads += int(line.split()[1])
                elif line.startswith('State:') and line.split()[1] == 'Z':
                    zombies += 1
        except (FileNotFoundError, ProcessLookupError):
            continue
    _allowed = threads < int(os.environ.get('POWER_MAX_HOST_THREADS', '6000')) and zombies < 64
    _sampled = time.monotonic()
    if not _allowed:
        print(f'Admission paused: host threads={threads}, zombies={zombies}', flush=True)
    return _allowed
