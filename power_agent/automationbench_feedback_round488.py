"""Model-specific AutomationBench sampling, using public errors and discovery novelty."""
import json
from collections import Counter
from power_agent.automationbench_feedback_round468 import decode,failure

RECIPES={
 'qwen_fixed_recovery':dict(thought_t=.6,action_t=.6,thought_p=0.,delta=.4,presence=.5,adaptive=False,window=2,repeats=2,novelty_patience=2,logical_patience=1,precision=.4,eta=.35),
 'qwen_novelty_pulse':dict(thought_t=.6,action_t=.6,thought_p=0.,delta=.25,presence=.35,adaptive=False,window=2,repeats=2,novelty_patience=2,logical_patience=2,precision=.4,eta=.35),
 'qwen_adaptive_tail':dict(thought_t=.6,action_t=.6,thought_p=0.,delta=.4,presence=.4,adaptive=True,window=2,repeats=2,novelty_patience=2,logical_patience=2,precision=.4,eta=.35,thought_guard=dict(chunk_tokens=4096,long_tokens=12288,temperature=.9,presence=.5,max_temperature=1.2,max_presence=1.25)),
 'glm_gentle_recovery':dict(thought_t=.6,action_t=.6,thought_p=0.,delta=.15,presence=.1,adaptive=True,window=1,repeats=3,novelty_patience=3,logical_patience=2,precision=.5,eta=.25),
 'glm_presence_recovery':dict(thought_t=.6,action_t=.6,thought_p=0.,delta=0.,presence=.25,adaptive=False,window=1,repeats=2,novelty_patience=2,logical_patience=2,precision=.6,eta=.25),
 'glm_cool_anchor':dict(thought_t=.45,action_t=.35,thought_p=0.,delta=.25,presence=.2,adaptive=True,window=1,repeats=3,novelty_patience=3,logical_patience=2,precision=.2,eta=.25),
}

class Adapter:
 def __init__(self,config):self.config=config
 def plan(self,messages):
  c=self.config;window=0;pressure=0.;kind=None;prior=None;repeat=logical_streak=novelty_streak=cycles=0;seen=set();known_endpoints=set();last={}
  for index,m in enumerate(messages):
   if m.get('role')!='assistant' or not m.get('tool_calls'):continue
   calls=[decode(v) for v in m['tool_calls']];identity=tuple(v.get('id') for v in calls)
   observations=[]
   for next_m in messages[index+1:]:
    if next_m.get('role')!='tool':break
    observations.append(next_m)
   if not observations or identity in seen:continue
   seen.add(identity);cycles+=1
   functions={v.get('id'):v.get('function',v) for v in calls}
   output=[decode(v.get('content','')) for v in observations]
   signatures=[dict(name=v.get('function',v).get('name'),arguments=decode(v.get('function',v).get('arguments',{}))) for v in calls]
   pair=json.dumps([signatures,output],sort_keys=True,ensure_ascii=False);repeat=repeat+1 if pair==prior else 1;prior=pair
   failures=[failure(v.get('content','')) for v in observations];precision='precision' in failures;logical='logical' in failures
   logical_streak=logical_streak+1 if logical else 0
   search_seen=False;new_endpoints=set();successful_fetch=False
   for ob,value in zip(observations,output):
    fn=functions.get(ob.get('tool_call_id'),{})
    if fn.get('name')=='api_search' and isinstance(value,dict) and isinstance(value.get('results'),list):
     search_seen=True;new_endpoints.update(str(r['id']) for r in value['results'] if isinstance(r,dict) and r.get('id'))
    if fn.get('name')=='api_fetch' and failure(ob.get('content','')) is None:successful_fetch=True
   fresh=bool(new_endpoints-known_endpoints);known_endpoints.update(new_endpoints)
   low_information=search_seen and not fresh and not successful_fetch
   if fresh or successful_fetch:novelty_streak=0
   elif low_information:novelty_streak+=1
   elif logical:novelty_streak=novelty_streak
   else:novelty_streak=0
   loop=repeat>=c['repeats'];novelty=novelty_streak>=c['novelty_patience'];logical_trigger=logical_streak>=c['logical_patience']
   trigger=precision or loop or novelty or logical_trigger
   if trigger:
    kind='precision' if precision else 'discovery_stall' if novelty else 'loop' if loop else 'logical';window=c['window'];pressure=min(1.,pressure+c['eta'])
   else:
    window=max(0,window-1);pressure*=.5
    if not window:kind=None
   last=dict(public_turn=cycles,public_error=precision or logical,active=window>0,active_error_kind=kind,pressure=pressure,remaining=window,repeated_action_output=loop,novelty_streak=novelty_streak,low_information_search=low_information,fresh_endpoint_evidence=fresh,logical_streak=logical_streak,service_error_observed='service' in failures)
  thought=dict(temperature=c['thought_t'],presence_penalty=c['thought_p'],top_p=.95,top_k=20);action=dict(temperature=c['action_t'],presence_penalty=0.,top_p=.95,top_k=20);stage='automation_anchor488'
  if window:
   strength=pressure if c['adaptive'] else 1.
   if kind=='precision':action['temperature']=c['precision'];stage='automation_precision488'
   else:thought.update(temperature=c['thought_t']+c['delta']*strength,presence_penalty=c['thought_p']+c['presence']*strength);stage='automation_discovery488' if kind=='discovery_stall' else 'automation_recovery488'
  state=dict(active=False,pressure=0.,remaining=0,public_turn=0);state.update(last)
  p=dict(thought_parameters=thought,action_parameters=action,thought_stage=stage,action_stage='automation_action488',split=thought!=action,state=state,observed_new_public_cycle=bool(cycles),verifier_feedback_used=False)
  if c.get('thought_guard'):p['thought_guard']=c['thought_guard']
  return p


def guarded_stage(generated,thinking,parameters,stage,requested,stops,think_end,config):
 """Keep the original clean first request; intervene only on an unfinished prefix."""
 if not thinking:return parameters,stage,requested,stops
 chunk=config.get('chunk_tokens',4096);requested=min(chunk,requested);stops=list(stops)
 if generated and think_end not in stops:stops.append(think_end)
 tail=generated[-2048:];counts=Counter(tuple(tail[i:i+32]) for i in range(max(0,len(tail)-31)))
 repetitive=bool(counts and max(counts.values())>=3)
 if len(generated)>=chunk and (repetitive or len(generated)>=config.get('long_tokens',12288)):
  dose=min(3,len(generated)//chunk)
  parameters=dict(parameters,temperature=max(parameters['temperature'],min(config.get('max_temperature',1.2),config['temperature']+.15*(dose-1))),presence_penalty=max(parameters['presence_penalty'],min(config.get('max_presence',1.25),config['presence']+.375*(dose-1))))
  stage='automation_tail_recovery488'
 return parameters,stage,requested,stops
