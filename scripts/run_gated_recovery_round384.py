"""Queue isolated full ClawArena variants on one already running local model."""
from pathlib import Path
import os
import shutil
import sys

ROOT = Path('/cpfs01/pnx/power_agent')
sys.path.insert(0, str(ROOT))
from scripts import run_qwen36_progress_round378 as runner
from power_agent.gated_recovery_round384 import VARIANTS, register
from power_agent.progress_sampling_round355 import RECIPES

register(RECIPES)
runner.POLICIES = (*runner.POLICIES, 'action_presence0', *VARIANTS)
original_prepare = runner.prepare


def prepare():
    plan = original_prepare()
    for name in ('gateway_source', 'terminal_source'):
        source = runner.R/name
        shutil.copyfile(ROOT/'power_agent/gated_recovery_round384.py',
                        source/'power_agent/gated_recovery_round384.py')
        path = source/'power_agent/progress_sampling_round355.py'
        text = path.read_text()
        if '# gated recovery round384' not in text:
            path.write_text(text + '\n# gated recovery round384\n'
                            'from power_agent.gated_recovery_round384 import GatedController, GatedRecipe, register\n'
                            'register(RECIPES)\nProgressController = GatedController\nRecipe = GatedRecipe\n')
    plan.update(exploratory_variants=list(VARIANTS),
                analysis='Seed333 is exploratory. Compare all variants with the same-seed controls; no claim from selecting the best result. Confirm selected candidates on new seeds.',
                changes='Public-feedback trigger and sampling only; original prompts, tasks, official verifiers and resource budgets retained.')
    runner.write(runner.R/'plan.json', plan)
    return plan


runner.prepare = prepare

if __name__ == '__main__':
    if '--dry-run' not in sys.argv and sys.executable != runner.GATEWAY_PYTHON:
        os.execve(runner.GATEWAY_PYTHON, [runner.GATEWAY_PYTHON, __file__, *sys.argv[1:]], runner.environment())
    runner.main()
