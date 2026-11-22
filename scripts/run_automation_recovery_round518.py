"""Preserve first-valid outcomes for the original-anchor recovery study."""
from pathlib import Path

R = Path('/cpfs01/pnx/power_agent')
source = (R / 'scripts/run_automation_backfill_round517.py').read_text()
source = source.replace('automation_backfill_gateway_round517.py',
                        'automation_recovery_gateway_round518.py')
exec(compile(source, str(R / 'scripts/run_automation_backfill_round517.py'), 'exec'))
