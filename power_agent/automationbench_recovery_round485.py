"""AutomationBench-only sampling from empty discovery cycles and unfinished thought."""
from collections import Counter
from power_agent.automationbench_feedback_round468 import Adapter as OriginalAdapter,decode

class Adapter(OriginalAdapter):
    def __init__(self,config,tuning):
        super().__init__(config);self.tuning=tuning

    def plan(self,messages):
        plan=super().plan(messages)
        streak=remaining=0;pressure=0.;observed=set()
        for index,message in enumerate(messages):
            if message.get('role')!='assistant' or not message.get('tool_calls'):continue
            calls=[decode(v) for v in message['tool_calls']]
            ids=tuple(c.get('id') for c in calls)
            observations=[]
            for following in messages[index+1:]:
                if following.get('role')!='tool':break
                observations.append(following)
            if not observations or ids in observed:continue
            observed.add(ids)
            search_only=all(c.get('function',c).get('name')=='api_search' for c in calls)
            outputs=[decode(v.get('content','')) for v in observations]
            empty=search_only and all(isinstance(v,dict) and v.get('results')==[] for v in outputs)
            streak=streak+1 if empty else 0
            if streak>=self.tuning.get('empty_cycles',2):
                remaining=self.config['window'];pressure=min(1.,pressure+.35)
            else:remaining=max(0,remaining-1);pressure*=.5
        plan['state'].update(empty_search_streak=streak,empty_search_recovery=remaining>0)
        if remaining and plan['state'].get('active_error_kind')!='precision':
            pressure=max(pressure,plan['state'].get('pressure',0.))
            plan['state'].update(active=True,active_error_kind='empty_search',remaining=max(remaining,plan['state'].get('remaining',0)),pressure=pressure)
            plan['thought_parameters']=dict(temperature=.6+self.config['delta']*pressure,presence_penalty=self.config['presence']*pressure,top_p=.95,top_k=20)
            plan['thought_stage']='automation_empty_search485';plan['split']=plan['thought_parameters']!=plan['action_parameters']
        if self.tuning.get('thought_guard'):plan['thought_guard']=self.tuning['thought_guard']
        return plan


def guarded_stage(generated,thinking,parameters,stage,requested,stops,think_end,config):
    """Resume the same sampled prefix; never discard tokens or insert thought text."""
    if not thinking:return parameters,stage,requested,stops
    chunk=config.get('chunk_tokens',4096)
    requested=min(requested,chunk)
    stops=list(stops)
    if think_end not in stops:stops.append(think_end)
    tail=generated[-2048:];grams=Counter(tuple(tail[i:i+32]) for i in range(max(0,len(tail)-31)))
    repetitive=bool(grams and max(grams.values())>=3)
    if len(generated)>=chunk and (repetitive or len(generated)>=config.get('long_tokens',12288)):
        parameters=dict(parameters,temperature=max(parameters['temperature'],config.get('temperature',.9)),presence_penalty=max(parameters['presence_penalty'],config.get('presence',.5)))
        stage='automation_thought_recovery485'
    return parameters,stage,requested,stops
