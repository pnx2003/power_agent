"""Two one-component controls of the original AutomationBench FCD decoder."""
from power_agent.automationbench_feedback_round468 import Adapter as OriginalAdapter

class Adapter(OriginalAdapter):
 def plan(self,messages):
  p=super().plan(messages);mode=self.config['ablation_mode']
  if p['state']['active']:
   precision=p['state'].get('active_error_kind')=='precision'
   if mode=='shared_phase_parameters':
    shared=dict(p['action_parameters'] if precision else p['thought_parameters'])
    p['thought_parameters']=dict(shared);p['action_parameters']=dict(shared)
    p['thought_stage']=p['action_stage']='automation_shared_phase499'
   elif mode=='untyped_error_recovery' and precision:
    c=self.config;strength=p['state']['pressure'] if c['adaptive'] else 1.
    thought=dict(temperature=.6,presence_penalty=0.,top_p=.95,top_k=20)
    if c['temperature']:thought['temperature']+=c['delta']*strength
    if c['presence_channel']:thought['presence_penalty']=c['presence']*strength
    p['thought_parameters']=thought
    p['action_parameters']=dict(temperature=.6,presence_penalty=0.,top_p=.95,top_k=20)
    p['thought_stage']='automation_untyped_explore499'
  if mode not in ('shared_phase_parameters','untyped_error_recovery'):raise ValueError(mode)
  p['split']=p['thought_parameters']!=p['action_parameters'];p['ablation_mode']=mode
  return p
