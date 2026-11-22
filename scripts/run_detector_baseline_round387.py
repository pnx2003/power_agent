"""Queue the existing three detector controls on an explicit isolated backend."""
import os
from pathlib import Path
import shutil
import sys

ROOT = Path('/cpfs01/pnx/power_agent')
sys.path.insert(0, str(ROOT))
from scripts import run_qwen36_progress_round378 as runner
from power_agent.stall_baselines_round379 import BASELINES

runner.POLICIES = (*runner.POLICIES, *BASELINES)
original_prepare = runner.prepare
BASE = ROOT/'artifacts/stall_baselines_round379_20261025/gateway_source'


def prepare():
    plan = original_prepare()
    source = runner.R/'gateway_source'
    for relative in ('power_agent/stall_baselines_round379.py',
                     'power_agent/clawarena_progress_round371.py',
                     'scripts/research_sampling_gateway_round326.py'):
        shutil.copyfile(BASE/relative, source/relative)
    path = source/'power_agent/progress_sampling_round355.py'
    text = path.read_text()
    if '# detector controls round387' not in text:
        path.write_text(text+'\n# detector controls round387\n'
                        'from power_agent.stall_baselines_round379 import StallBaselineController\n'
                        'ProgressController = StallBaselineController\n')
    plan.update(detector_controls=list(BASELINES),
                baseline_scope='Existing recent-window, normalized-cycle, and Sentry-inspired detector controls; not full-paper Sentry reproduction.',
                auxiliary_costs='LLM detection calls use the same physical request slots and are logged separately.')
    runner.write(runner.R/'plan.json', plan)
    return plan


runner.prepare = prepare

if __name__ == '__main__':
    if '--dry-run' not in sys.argv and sys.executable != runner.GATEWAY_PYTHON:
        os.execve(runner.GATEWAY_PYTHON, [runner.GATEWAY_PYTHON, __file__, *sys.argv[1:]], runner.environment())
    runner.main()
