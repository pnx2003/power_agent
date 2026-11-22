"""Automation-only calibration of nucleus support and feedback-triggered sampling."""
from power_agent.automationbench_feedback_round488 import Adapter as FeedbackAdapter

COMMON=dict(thought_p=0.,adaptive=True,window=1,repeats=3,novelty_patience=4,logical_patience=2,eta=.25)
RECIPES={
 'qwen_broad_anchor':dict(COMMON,thought_t=.7,action_t=.7,delta=.3,presence=.25,window=2,precision=.45,thought_top_p=1.,thought_top_k=-1,action_top_p=1.,action_top_k=-1),
 'qwen_support_pulse':dict(COMMON,thought_t=.6,action_t=.6,delta=.3,presence=.25,adaptive=False,precision=.4,recovery_top_p=1.,recovery_top_k=-1,precision_top_p=.98,precision_top_k=50),
 'glm_cool_wide':dict(COMMON,thought_t=.5,action_t=.5,delta=.15,presence=.1,logical_patience=3,precision=.35,thought_top_p=.98,thought_top_k=50,action_top_p=.98,action_top_k=50,recovery_top_p=1.,recovery_top_k=-1),
 'glm_precision_wide':dict(COMMON,thought_t=.6,action_t=.6,delta=0.,presence=.1,logical_patience=3,precision=.45,recovery_top_p=.98,recovery_top_k=50,precision_top_p=.98,precision_top_k=50),
}

class Adapter(FeedbackAdapter):
 def plan(self,messages):
  plan=super().plan(messages);c=self.config
  for phase in ['thought','action']:
   plan[phase+'_parameters'].update(top_p=c.get(phase+'_top_p',.95),top_k=c.get(phase+'_top_k',20))
  state=plan['state']
  if state['active']:
   if state.get('active_error_kind')=='precision':
    plan['action_parameters'].update(top_p=c.get('precision_top_p',plan['action_parameters']['top_p']),top_k=c.get('precision_top_k',plan['action_parameters']['top_k']))
   else:
    plan['thought_parameters'].update(top_p=c.get('recovery_top_p',plan['thought_parameters']['top_p']),top_k=c.get('recovery_top_k',plan['thought_parameters']['top_k']))
  plan['split']=plan['thought_parameters']!=plan['action_parameters']
  plan['sampling_support_calibration']='automation489'
  return plan
