"""Run missing audio coverage for the existing frozen Claw comparisons."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import run_main_ablation_round404 as driver

driver.runner.POLICIES = (*driver.runner.POLICIES, 'typed_no_loop',
    'ablate_adaptive_strength', 'ablate_precision_action',
    'action_presence0', 'fixed_t080_p050')

if __name__ == '__main__':
    driver.runner.main()
