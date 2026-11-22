"""Isolated follow-up ClawArena variants; preserve all earlier experimental outcomes."""
import os
from pathlib import Path
import shutil
import sys

ROOT = Path('/cpfs01/pnx/power_agent')
sys.path.insert(0, str(ROOT))
from scripts import run_qwen36_progress_round378 as runner
from power_agent.claw_recovery_round386 import VARIANTS, register
from power_agent.progress_sampling_round355 import RECIPES

register(RECIPES)
runner.POLICIES = (*runner.POLICIES, 'action_cool_presence0', 'fixed_t080_p050', *VARIANTS)
original_prepare = runner.prepare


def prepare():
    plan = original_prepare()
    for name in ('gateway_source', 'terminal_source'):
        source = runner.R/name
        for filename in ('claw_recovery_round386.py', 'gated_recovery_round384.py'):
            shutil.copyfile(ROOT/'power_agent'/filename, source/'power_agent'/filename)
        path = source/'power_agent/progress_sampling_round355.py'
        text = path.read_text()
        if '# ClawArena recovery round386' not in text:
            path.write_text(text+'\n# ClawArena recovery round386\n'
                            'from power_agent.claw_recovery_round386 import ClawController, ClawRecipe, register\n'
                            'register(RECIPES)\nProgressController = ClawController\nRecipe = ClawRecipe\n')
    controls = ROOT/'artifacts/gated_recovery_round384_20261026/jobs'
    plan.update(exploratory_variants=list(VARIANTS), static_controls=['action_cool_presence0', 'fixed_t080_p050'],
                reused_control_seed333=str(controls/'clawarena_fixed_explore_s333/report.json'),
                analysis='Seed333 exploratory: report all variants and official SMS/MQS/TCR. Do not select by pass count alone. Seed444 requires fresh fixed_explore control and validation of a frozen choice.',
                fidelity='Same full19 tasks, prompts, worker policy, resource budgets, verifiers and model; only manager sampling and public trigger differ.')
    runner.write(runner.R/'plan.json', plan)
    return plan


runner.prepare = prepare

if __name__ == '__main__':
    if '--dry-run' not in sys.argv and sys.executable != runner.GATEWAY_PYTHON:
        os.execve(runner.GATEWAY_PYTHON, [runner.GATEWAY_PYTHON, __file__, *sys.argv[1:]], runner.environment())
    runner.main()
