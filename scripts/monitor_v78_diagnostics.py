"""Background status snapshots; exits after all recorded runners exit."""

import json
import time
from pathlib import Path

from scripts.check_v78_diagnostics import check


def main():
    while True:
        report = check()
        running = sum(cell['process_alive'] for cell in report['cells'])
        if not running:
            print(json.dumps(dict(event='monitor_finished', at=report['at'], arms=report['arms'])), flush=True)
            return
        time.sleep(120)


if __name__ == '__main__':
    main()
