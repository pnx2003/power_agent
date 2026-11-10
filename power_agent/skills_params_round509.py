"""Parameterize phase anchors and feedback recovery without extra actor calls."""
class Adapter:
 def __init__(self,controller,config):
  self.controller=controller;self.config=config
  if 'window' in config:
   from dataclasses import replace
   controller.recipe=replace(controller.recipe,window=int(config['window']))
 def plan(self,messages):
  p=self.controller.plan(messages);c=self.config;s=p['state'];pressure=s.get('pressure',0.) if s.get('active') else 0.
  thought=dict(temperature=c.get('thought_anchor',.6),presence_penalty=c.get('thought_presence_anchor',0.),top_p=.95,top_k=20)
  action=dict(thought,temperature=c.get('action_anchor',.6),presence_penalty=c.get('action_presence_anchor',0.))
  stage='nominal509'
  if s.get('active'):
   if s.get('active_error_kind')=='precision':action['temperature']=c.get('precision',.4);stage='precision509'
   else:
    thought['temperature']+=c['delta']*pressure;thought['presence_penalty']+=c['presence']*pressure
    if 'presence_ceiling' in c:thought['presence_penalty']=min(c['presence_ceiling'],thought['presence_penalty'])
    action['temperature']=max(.15,action['temperature']-c.get('action_cooling',0.)*pressure);stage='recovery509'
  if c.get('single_call_recovery532') and s.get('active'):
   if s.get('active_error_kind')=='precision':thought=dict(action)
   else:action=dict(thought)
  p.update(thought_parameters=thought,action_parameters=action,thought_stage=stage,action_stage=stage,split=thought!=action)
  return p
