"""Keep the original public-feedback sampler and add bounded action-stall recovery."""
from power_agent.automation_qwen_params_round506 import Adapter as Original
from power_agent.public_action_stall_round511 import action_stall
class Adapter(Original):
 def plan(self,messages):
  p=super().plan(messages);c=self.config;fb=action_stall(messages,c.get('action_repeat_threshold',3),c.get('action_repeat_window',6))
  if c.get('action_repeat_threshold') and fb['active'] and not p['state'].get('active'):
   strength=min(1.,.35*(fb['occurrences']-fb['threshold']+1))
   p['thought_parameters']['temperature']=c.get('thought_anchor',.6)+c['delta']*strength
   p['thought_parameters']['presence_penalty']=c.get('thought_presence_anchor',0.)+c['presence']*strength
   p['action_parameters']['temperature']=max(.15,c.get('action_anchor',.6)-c.get('action_cooling',0.)*strength)
   p['state'].update(active=True,active_error_kind='action_only_stall',pressure=strength);p['thought_stage']='action_stall_recovery511'
  elif p['state'].get('active') and p['state'].get('active_error_kind')!='precision':
   p['action_parameters']['temperature']=max(.15,p['action_parameters']['temperature']-c.get('action_cooling',0.)*p['state'].get('pressure',0.))
  start=c.get('late_after',0)
  if start and fb['public_cycles']>=start:
   fraction=min(1.,(fb['public_cycles']-start+1)/start)
   for key in ('thought_parameters','action_parameters'):p[key]['temperature']=max(.15,p[key]['temperature']-c.get('late_cooling',.15)*fraction)
  p['state']['public_action_stall511']=fb;p['split']=p['thought_parameters']!=p['action_parameters'];return p
