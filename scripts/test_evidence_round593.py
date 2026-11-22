"""Check controller identity, final masks, and schedule independence."""
import copy
import json
from pathlib import Path
from power_agent.clawarena_progress_round371 import ClawProgress
from power_agent.skills_params_round509 import Adapter
from power_agent.evidence_controls_round593 import SkillsAblation,ScheduledClaw
R=Path('/cpfs01/pnx/power_agent');D=R/'artifacts/qwen35_evidence_priority_round593_20261114'
class Public:
 def __init__(self,state):self.state=state
 def plan(self,messages):return dict(state=copy.deepcopy(self.state),observed_new_public_cycle=True)
config=dict(thought_anchor=.6,action_anchor=.6,delta=.6,presence=.3,window=2,precision=.4,action_cooling=.2)
# Synthetic state provider intentionally has no recipe for parameter-only tests.
for active in (False,True):
 for kind in ('runtime','precision'):
  state=dict(active=active,active_error_kind=kind,pressure=.35)
  base=Adapter.__new__(Adapter);base.controller=Public(state);base.config=config
  wrapper=SkillsAblation(base,'reference')
  assert wrapper.plan([])['thought_parameters']==base.plan([])['thought_parameters']
  assert wrapper.plan([])['action_parameters']==base.plan([])['action_parameters']
  t=SkillsAblation(base,'temperature_only').plan([])
  assert t['thought_parameters']['presence_penalty']==0 and t['action_parameters']['presence_penalty']==0
  p=SkillsAblation(base,'presence_only').plan([])
  assert p['thought_parameters']['temperature']==.6 and p['action_parameters']['temperature']==.6
  c=SkillsAblation(base,'constant_intensity').plan([])
  if active and kind!='precision':assert c['thought_parameters']['temperature']==1.2 and c['action_parameters']['temperature']==.4-0.00000000000000006
profile=json.loads((D/'jobs/claw_fcd_s222/job.json').read_text())['progress_profile']
calibration=json.loads((D/'claw_schedule_calibration.json').read_text())
for mode in ('random','periodic'):
 adapters=[ScheduledClaw(ClawProgress(profile),mode,calibration,222) for _ in range(2)]
 states=[[],[]]
 for i in range(100):
  for k,adapter in enumerate(adapters):
   messages=[dict(role='user',content='same public task'),dict(role='assistant',tool_calls=[dict(function=dict(name='bash',arguments='ls'))]),dict(role='tool',tool_call_id=str(i),content='Error: failed' if k else 'success')]
   p=adapter.plan(messages);states[k].append((p['state']['active'],p['state']['pressure'],p['thought_parameters'],p['action_parameters']))
 assert states[0]==states[1],mode
# Actual recipe masks disable errors/loops before the first state is created.
for mode in ('no_error','no_loop','matched_static'):
 base=Adapter(ClawProgress(profile),config);SkillsAblation(base,mode)
 if mode in ('no_error','matched_static'):assert not base.controller.recipe.errors
 if mode in ('no_loop','matched_static'):assert not base.controller.recipe.loops
print('Controller identity, output masks, and feedback-independent schedules: PASS')
