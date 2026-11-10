"""Run the existing official adapter and persist each finished rollout."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_automationbench_baseline as baseline

original_install = baseline.install_progress_export


def serialized(value):
    if hasattr(value, 'model_dump'):
        return value.model_dump(mode='json')
    raise TypeError(type(value).__name__)


def install_export(output):
    original_install(output)
    from automationbench.scripts import eval as official
    original_callbacks = official._build_progress_callbacks

    def callbacks():
        on_start, original_progress = original_callbacks()

        def progress(all_outputs, new_outputs, new_metadata):
            original_progress(all_outputs, new_outputs, new_metadata)
            with output.with_suffix('.completed.jsonl').open('a') as stream:
                for item in new_outputs:
                    stream.write(json.dumps(item, default=serialized, ensure_ascii=False) + '\n')

        return on_start, progress

    official._build_progress_callbacks = callbacks


baseline.install_progress_export = install_export

if __name__ == '__main__':
    baseline.main()
