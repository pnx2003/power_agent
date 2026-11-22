"""Detect consecutive public action/output stalls, not lifetime revisits."""
import json
from power_agent.clawarena_feedback_signal_round309 import _strings
class Adapter:
 def __init__(self,controller,minimum=2):
  self.controller=controller;self.minimum=int(minimum);self.history={}
  self.base=controller
  while not hasattr(self.base,'conversations'):self.base=self.base.controller
 def plan(self,messages):
  root=next((m.get('content') for m in messages if m.get('role')=='user'),None);key=json.dumps(root,ensure_ascii=False,sort_keys=True)
  last=max((i for i,m in enumerate(messages) if m.get('role')=='assistant'),default=-1)
  results=[m for m in messages[last+1:] if m.get('role')=='tool'];identity=tuple(m.get('tool_call_id') for m in results)
  previous=self.history.get(key);signature=None
  if results:
   commands=tuple(json.dumps(c.get('function',{}),sort_keys=True,ensure_ascii=False) for c in (messages[last].get('tool_calls',[]) if last>=0 else []))
   output='\n'.join(t for m in results for t in _strings(m.get('content','')));signature=(commands,output)
  fresh=bool(results and (previous is None or previous['identity']!=identity))
  if fresh:
   streak=previous['streak']+1 if previous and previous['signature']==signature else 1
   conversation=self.base.conversations.get(key)
   if conversation and (not previous or previous['signature']!=signature or streak==self.minimum-1):conversation['controller'].action_outputs.clear()
   self.history[key]=dict(identity=identity,signature=signature,streak=streak)
  p=self.controller.plan(messages);p['consecutive_loop532']=dict(minimum=self.minimum,streak=self.history.get(key,{}).get('streak',0));return p
