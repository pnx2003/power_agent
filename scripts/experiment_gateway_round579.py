"""Apply sharing to the original published Skills/Claw reference, on explicit hosts."""
from pathlib import Path
R = Path('/cpfs01/pnx/power_agent')
source = (R/'scripts/experiment_gateway_round509.py').read_text()
needle = "if JOB.get('consecutive_loop532'):"
patch = """if JOB.get('routing_ablation579') == 'shared_phase_parameters':
 from power_agent.routing_ablation_round579 import SharedPhaseAdapter
 host.progress_adapter=SharedPhaseAdapter(host.progress_adapter)
if JOB.get('consecutive_loop532'):"""
assert needle in source
source = source.replace(needle, patch)
exec(compile(source, str(R/'scripts/experiment_gateway_round509.py'), 'exec'))
