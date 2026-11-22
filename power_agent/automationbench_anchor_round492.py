"""Calibrate nominal decoding around the original FCD controller, unchanged triggers."""
from power_agent.automationbench_feedback_round468 import Adapter as OriginalAdapter,CONFIGS
BASE=CONFIGS['auto_typed_balanced_p2468']
RECIPES={
 'qwen_main_wide_anchor':dict(BASE,nominal_temperature=.7,top_p=1.,top_k=-1),
 'qwen_main_thought_presence':dict(BASE,nominal_thought_presence=.1),
 'qwen_wide_diagnostic_control':dict(BASE,errors=False,loops=False,nominal_temperature=.7,top_p=1.,top_k=-1),
 'glm_main_wide_anchor':dict(BASE,top_p=.98,top_k=50),
}
class Adapter(OriginalAdapter):
 def plan(self,messages):
  p=super().plan(messages);c=self.config;offset=c.get('nominal_temperature',.6)-.6
  for phase in ('thought','action'):
   a=p[phase+'_parameters']
   if phase!='action' or p['state'].get('active_error_kind')!='precision':a['temperature']+=offset
   a.update(top_p=c.get('top_p',.95),top_k=c.get('top_k',20))
  p['thought_parameters']['presence_penalty']+=c.get('nominal_thought_presence',0.)
  p['split']=p['thought_parameters']!=p['action_parameters']
  return p
