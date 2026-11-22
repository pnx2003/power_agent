"""Resume the frozen persistent461 controller on the current explicit model route."""
from pathlib import Path

R = Path('/cpfs01/pnx/power_agent')
outer = (R / 'scripts/experiment_gateway_round509.py').read_text()
insertion = """
s=s.replace('install(sampling)\\nfrom scripts',
    'install(sampling)\\nfrom power_agent.skills_mainline_scale_round461 import install as install461\\ninstall461(sampling)\\nfrom scripts')
"""
outer = outer.replace('a=s.index(', insertion + 'a=s.index(', 1)
exec(compile(outer, str(R / 'scripts/experiment_gateway_round509.py'), 'exec'))
