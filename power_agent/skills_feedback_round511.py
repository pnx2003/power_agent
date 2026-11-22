"""Base-anchored feedback shaping with action-stall and late-stage calibration."""
from power_agent.skills_params_round509 import Adapter as PhaseAdapter
from power_agent.public_action_stall_round511 import action_stall
class Adapter(PhaseAdapter):
 def plan(self,messages):
  p=super().plan(messages);c=self.config
  feedback=action_stall(messages,c.get('action_repeat_threshold',3),c.get('action_repeat_window',6))
  if c.get('action_repeat_threshold') and feedback['active'] and not p['state'].get('active'):
   strength=min(1.,.35*(feedback['occurrences']-feedback['threshold']+1))
   p['thought_parameters'].update(temperature=c.get('thought_anchor',.6)+c['delta']*strength,presence_penalty=c['presence']*strength)
   p['action_parameters']['temperature']=max(.15,c.get('action_anchor',.6)-c.get('action_cooling',0.)*strength)
   p['state'].update(active=True,active_error_kind='action_only_stall',pressure=strength)
   p['thought_stage']='action_stall_recovery511';p['action_stage']='stable_action511'
  start=c.get('late_after',0)
  if start and feedback['public_cycles']>=start:
   fraction=min(1.,(feedback['public_cycles']-start+1)/start)
   p['thought_parameters']['temperature']=max(.2,p['thought_parameters']['temperature']-c.get('late_cooling',.15)*fraction)
   p['action_parameters']['temperature']=max(.15,p['action_parameters']['temperature']-c.get('late_cooling',.15)*fraction)
   p['thought_stage']+='_late_calibration511'
  p['state']['public_action_stall511']=feedback;p['split']=p['thought_parameters']!=p['action_parameters'];return p
