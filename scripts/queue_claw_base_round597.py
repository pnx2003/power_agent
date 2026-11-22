"""Use the same full-roster supervisor for the missing matched Base controls."""
from pathlib import Path
R=Path('/cpfs01/pnx/power_agent')
s=(R/'scripts/queue_claw_repeat_round596.py').read_text().replace("D=P/'claw_final_repeat596'","D=P/'claw_base597'")
exec(compile(s,str(R/'scripts/queue_claw_repeat_round596.py'),'exec'),dict(__name__='__main__',__file__=str(R/'scripts/queue_claw_repeat_round596.py')))
