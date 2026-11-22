"""Count recently executed equivalent actions, independently of changing output."""
import json
from collections import Counter

def action_stall(messages,threshold=3,window=6):
 signatures=[];seen=set()
 for i,m in enumerate(messages):
  if m.get('role')!='assistant' or not m.get('tool_calls'):continue
  if i+1>=len(messages) or messages[i+1].get('role')!='tool':continue
  calls=[];ids=[]
  for raw in m['tool_calls']:
   c=json.loads(raw) if isinstance(raw,str) else raw;f=c.get('function',c);args=f.get('arguments',{})
   if isinstance(args,str):
    try:args=json.loads(args)
    except ValueError:pass
   calls.append(dict(name=f.get('name'),arguments=args));ids.append(c.get('id'))
  identity=tuple(ids)
  if identity and any(identity):
   if identity in seen:continue
   seen.add(identity)
  if calls:signatures.append(json.dumps(calls,sort_keys=True,ensure_ascii=False))
 recent=signatures[-window:];count=Counter(recent).get(recent[-1],0) if recent else 0
 return dict(active=count>=threshold,occurrences=count,threshold=threshold,public_cycles=len(signatures))
