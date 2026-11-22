"""Single-component removals of the selected coupled SkillsBench controller."""
class Adapter:
 def __init__(self,base,mode):self.base=base;self.mode=mode
 def plan(self,messages):
  p=self.base.plan(messages);mode=self.mode;c=self.base.config;s=p['state'];thought=dict(p['thought_parameters']);action=dict(p['action_parameters'])
  if s.get('active') and (mode=='no_adaptive' or mode=='untyped_error_recovery' and s.get('active_error_kind')=='precision'):
   pressure=1. if mode=='no_adaptive' else s.get('pressure',0.)
   if mode=='no_adaptive' and s.get('active_error_kind')=='precision':pass
   else:
    thought.update(temperature=c['thought_anchor']+c['delta']*pressure,presence_penalty=c['presence']*pressure)
    action.update(temperature=max(.15,c['action_anchor']-c.get('action_cooling',0.)*pressure),presence_penalty=0.)
  if mode=='temperature_only':thought['presence_penalty']=0.;action['presence_penalty']=0.
  if mode=='presence_only':thought['temperature']=c['thought_anchor'];action['temperature']=c['action_anchor']
  if mode=='shared_phase_parameters':action=dict(thought)
  p.update(thought_parameters=thought,action_parameters=action,split=thought!=action,ablation552=mode)
  return p
