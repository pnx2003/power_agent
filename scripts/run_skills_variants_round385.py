"""Run isolated full81 SkillsBench variants through the existing official adapter."""
from pathlib import Path
import os
import shutil
import sys

ROOT = Path('/cpfs01/pnx/power_agent')
sys.path.insert(0, str(ROOT))
from scripts import run_qwen36_progress_round378 as runner
from power_agent.skills_recovery_round385 import VARIANTS, register
from power_agent.progress_sampling_round355 import RECIPES

register(RECIPES)
runner.POLICIES = (*runner.POLICIES, *VARIANTS)
original_prepare = runner.prepare


def prepare():
    plan = original_prepare()
    for name in ('gateway_source', 'terminal_source'):
        source = runner.R/name
        shutil.copyfile(ROOT/'power_agent/skills_recovery_round385.py', source/'power_agent/skills_recovery_round385.py')
        path = source/'power_agent/progress_sampling_round355.py'
        text = path.read_text()
        if '# SkillsBench recovery round385' not in text:
            path.write_text(text+'\n# SkillsBench recovery round385\n'
                            'from power_agent.skills_recovery_round385 import SkillsController, SkillsRecipe, register\n'
                            'register(RECIPES)\nProgressController = SkillsController\nRecipe = SkillsRecipe\n')
    plan.update(exploratory_variants=list(VARIANTS),
                benchmark_adaptation='Same public-feedback sampling principle; no successful-repeat loop trigger in SkillsBench. Confirm two public failures, one mild pulse, immediate reset on clean feedback; precision variant changes actions only.',
                interpretation='Full81 same-seed comparison with fixed_explore. Report every valid zero; infrastructure-missing stays unknown. Fresh seeds required before a claim.')
    runner.write(runner.R/'plan.json', plan)
    return plan


runner.prepare = prepare

if __name__ == '__main__':
    if '--dry-run' not in sys.argv and sys.executable != runner.GATEWAY_PYTHON:
        os.execve(runner.GATEWAY_PYTHON, [runner.GATEWAY_PYTHON, __file__, *sys.argv[1:]], runner.environment())
    runner.main()
