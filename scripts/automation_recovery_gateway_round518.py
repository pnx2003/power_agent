"""Run the original-anchor recovery study through shared low-priority slots."""
from pathlib import Path

R = Path('/cpfs01/pnx/power_agent')
source = (R / 'scripts/automation_backfill_gateway_round517.py').read_text()
needle = "extra='''"
assert needle in source
source = source.replace(needle,
    "outer=outer.replace('power_agent.automation_qwen_params_round506',"
    "'power_agent.automation_recovery_round518')\n" + needle)
exec(compile(source, str(R / 'scripts/automation_backfill_gateway_round517.py'), 'exec'))
