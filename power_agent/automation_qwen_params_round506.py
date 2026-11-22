"""Phase calibration and a public search-only cycle signal for bounded recovery."""
from power_agent.automationbench_feedback_round468 import Adapter as Original,decode
class Adapter(Original):
 def plan(self,messages):
  c=self.config;classified=0;observations=messages
  if c.get('typed_interface535'):
   import json
   observations=[]
   for m in messages:
    value=decode(m.get('content')) if m.get('role')=='tool' else None
    error=value.get('error') if isinstance(value,dict) else None
    if isinstance(error,dict) and error.get('code')==404 and str(error.get('message','')).startswith('No handler for '):
     value=dict(value,error=dict(error,code=422));m=dict(m,content=json.dumps(value));classified+=1
    observations.append(m)
  p=super().plan(observations);p['interface_precision535']=classified;streak=0
  for i,m in enumerate(messages):
   if m.get('role')!='assistant' or not m.get('tool_calls'):continue
   if i+1>=len(messages) or messages[i+1].get('role')!='tool':continue
   calls=[decode(x) for x in m['tool_calls']];names=[x.get('function',x).get('name') for x in calls if isinstance(x,dict)]
   streak=streak+1 if names and all(n=='api_search' for n in names) else 0
  threshold=c.get('search_streak',0)
  search_active=bool(threshold and threshold<=streak<threshold+c['window'] and p['state'].get('active_error_kind')!='precision')
  if search_active:
   pressure=min(1.,.35*(streak-threshold+1));p['thought_parameters'].update(temperature=.6+c['delta']*pressure,presence_penalty=c['presence']*pressure)
   p['thought_stage']='search_only_recovery506';p['state'].update(active=True,active_error_kind='search_only',pressure=pressure,remaining=threshold+c['window']-streak)
  for phase in ['thought','action']:
   a=p[phase+'_parameters'];nominal=c.get(phase+'_anchor',.6)
   if phase=='thought' or p['state'].get('active_error_kind')!='precision':a['temperature']+=nominal-.6
   if phase=='thought':a['presence_penalty']+=c.get('thought_presence_anchor',0.)
  for phase in ['thought','action']:
   for name in ('top_p','top_k'):
    if 'support532_'+name in c:p[phase+'_parameters'][name]=c['support532_'+name]
  p['state'].update(search_only_cycles=streak,search_only_recovery=search_active);p['split']=p['thought_parameters']!=p['action_parameters'];return p
