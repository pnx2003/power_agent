"""Adapt public Claw tool cycles to the existing progress sampling controller.

Round correctness feedback is deliberately excluded. Each manager conversation
has its own state, including separate native preflight conversations.
"""
import json

from power_agent.clawarena_feedback_signal_round309 import NOTIFICATIONS,_strings
from power_agent.clawarena_feedback_round328 import tool_error
from power_agent.progress_sampling_round355 import ProgressController,Recipe


class ClawProgress:
    def __init__(self,profile,error_detector=tool_error):
        self.recipe=Recipe(**profile)
        self.error_detector=error_detector
        self.conversations={}

    def plan(self,messages):
        root=next((m.get('content') for m in messages if m.get('role')=='user'),None)
        key=json.dumps(root,ensure_ascii=False,sort_keys=True)
        if key not in self.conversations:
            controller=ProgressController('typed_adaptive_stall')
            controller.recipe=self.recipe
            self.conversations[key]=dict(controller=controller,seen=set())
        conversation=self.conversations[key]
        controller=conversation['controller']
        last=max((i for i,m in enumerate(messages) if m.get('role')=='assistant'),default=-1)
        results=[m for m in messages[last+1:] if m.get('role')=='tool']
        notifications=[part for m in messages[last+1:] if m.get('role')=='user'
                       for text in _strings(m.get('content','')) for part in NOTIFICATIONS.findall(text)]
        # Tool-call identifiers distinguish completed actions; exact notification
        # text prevents replaying the same background completion on provider retry.
        observed_key=(tuple(m.get('tool_call_id') for m in results),tuple(notifications))
        observed=False
        if (results or notifications) and observed_key not in conversation['seen']:
            conversation['seen'].add(observed_key)
            calls=messages[last].get('tool_calls',[]) if last>=0 else []
            commands=[json.dumps(c.get('function',{}),sort_keys=True,ensure_ascii=False) for c in calls]
            output='\n'.join([text for m in results for text in _strings(m.get('content',''))]+notifications)
            controller.observe(bool(self.error_detector(messages)),commands,output,public_delta=output)
            observed=True
        thought,thought_stage=controller.parameters(True)
        action,action_stage=controller.parameters(False)
        split=self.recipe.always_split or self.recipe.action_mode!='hot' and bool(controller.remaining)
        return dict(thought_parameters=thought,action_parameters=action,thought_stage=thought_stage,
                    action_stage=action_stage,split=split,state=dict(controller.last),
                    observed_new_public_cycle=observed,verifier_feedback_used=False)


def progress_plan(plan,thinking,remaining):
    prefix='thought' if thinking else 'action'
    return plan[prefix+'_parameters'],plan[prefix+'_stage'],remaining,bool(thinking and plan['split'])
