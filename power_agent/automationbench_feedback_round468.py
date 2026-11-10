"""Typed, bounded recovery from public API feedback; clean decoding stays base."""
import json

CONFIGS={}
for envelope,delta,presence,window,repeats in [
    ('cautious',.2,.1,1,3),('balanced',.45,.25,2,2),('persistent',.65,.5,2,3)]:
    for precision in [.2,.4]:
        name=f'auto_typed_{envelope}_p{int(precision*10)}468'
        CONFIGS[name]=dict(delta=delta,presence=presence,window=window,repeats=repeats,
            precision=precision,errors=True,loops=True,adaptive=True,
            temperature=True,presence_channel=True)


def ablation(config,mode):
    c=dict(config)
    if mode=='no_error':c['errors']=False
    elif mode=='no_loop':c['loops']=False
    elif mode=='no_adaptive':c['adaptive']=False
    elif mode=='temperature_only':c['presence_channel']=False
    elif mode=='presence_only':c['temperature']=False
    else:raise ValueError(mode)
    return c


def decode(value):
    if isinstance(value,str):
        try:return json.loads(value)
        except ValueError:return value
    return value


def failure(content):
    value=decode(content)
    if not isinstance(value,dict):return None
    error=value.get('error')
    code=(error.get('code') if isinstance(error,dict) else None) or value.get('status_code')
    if code in [429,500,502,503,504]:return 'service'
    if code in [400,405,415,422]:return 'precision'
    if error or value.get('is_error') is True or value.get('success') is False:
        return 'logical'
    return None


class Adapter:
    def __init__(self,config):self.config=config

    def plan(self,messages):
        c=self.config;remaining=0;pressure=0.;kind=None;previous=None;repeats=0;cycles=0
        seen=set();last=dict(public_error=False,repeated_action_output=False,active=False,
                             pressure=0.,remaining=0,public_turn=0)
        for index,message in enumerate(messages):
            if message.get('role')!='assistant' or not message.get('tool_calls'):continue
            calls=[];ids=[]
            for encoded in message['tool_calls']:
                call=decode(encoded)
                if not isinstance(call,dict):continue
                ids.append(call.get('id'))
                function=call.get('function',call)
                calls.append(dict(name=function.get('name'),arguments=decode(function.get('arguments',{}))))
            observations=[]
            for following in messages[index+1:]:
                if following.get('role')!='tool':break
                observations.append(following)
            if not observations:continue
            identity=tuple(ids)
            if identity and identity in seen:continue
            seen.add(identity);cycles+=1
            output=[decode(m.get('content','')) for m in observations]
            signature=json.dumps([calls,output],sort_keys=True,ensure_ascii=False)
            repeats=repeats+1 if signature==previous else 1;previous=signature
            errors=[failure(m.get('content','')) for m in observations]
            detected='precision' if 'precision' in errors else 'logical' if 'logical' in errors else None
            loop=bool(c['loops'] and calls and repeats>=c['repeats'])
            trigger=loop or bool(c['errors'] and detected)
            if trigger:
                kind=detected if detected=='precision' else 'loop' if loop else detected
                remaining=c['window'];pressure=min(1.,pressure+.35)
            else:
                remaining=max(0,remaining-1);pressure*=.5
                if not remaining:kind=None
            last=dict(public_error=bool(detected),detected_error_kind=detected,
                active_error_kind=kind,repeated_action_output=loop,occurrences=repeats,
                active=remaining>0,remaining=remaining,pressure=pressure,public_turn=cycles,
                service_error_observed='service' in errors)
        thought=dict(temperature=.6,presence_penalty=0.,top_p=.95,top_k=20)
        action=dict(thought);phase='automation_base468'
        if remaining:
            strength=pressure if c['adaptive'] else 1.
            if kind=='precision':
                if c['temperature']:action['temperature']=c['precision']
                phase='automation_precision468'
            else:
                if c['temperature']:thought['temperature']=.6+c['delta']*strength
                if c['presence_channel']:thought['presence_penalty']=c['presence']*strength
                phase='automation_explore468'
        return dict(thought_parameters=thought,action_parameters=action,
            thought_stage=phase,action_stage='automation_stable_action468',
            split=thought!=action,state=last,observed_new_public_cycle=bool(cycles),
            verifier_feedback_used=False)
