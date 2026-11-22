"""Change public-feedback gates while retaining the incumbent Auto decoding recipe."""
import copy
from dataclasses import replace
from power_agent.selective_feedback_round615 import Automation
from power_agent.automationbench_feedback_round468 import decode


class AutomationGate:
    def __init__(self, config, gate, mode='main'):
        self.config, self.gate, self.mode = config, gate, mode
        self.signal = Automation(dict(window=config['window'], error_streak=2,
                                      loop_repeats=config['repeats']))
        self.signal.recipe=replace(self.signal.recipe,errors=mode!='no_error',loops=mode!='no_loop',adaptive=mode!='constant_intensity')

    def plan(self, messages):
        c=self.config
        p=self.signal.plan(messages)
        state=p['state']
        streak=0
        for i,m in enumerate(messages):
            if m.get('role')!='assistant' or not m.get('tool_calls'):
                continue
            if i+1>=len(messages) or messages[i+1].get('role')!='tool':
                continue
            calls=[decode(x) for x in m['tool_calls']]
            names=[x.get('function',x).get('name') for x in calls if isinstance(x,dict)]
            streak=streak+1 if names and all(n=='api_search' for n in names) else 0
        threshold=c.get('search_streak',0)
        search=bool(self.mode!='no_loop' and threshold and threshold<=streak<threshold+c['window'] and state.get('active_error_kind')!='precision')
        if self.gate=='search_guarded':
            search=search and bool((self.mode!='no_error' and state.get('public_error')) or state.get('repeated_action_output')) and not state.get('infrastructure_suppressed')
        if search:
            state.update(active=True,active_error_kind='search_only',pressure=1. if self.mode=='constant_intensity' else min(1.,.35*(streak-threshold+1)),remaining=threshold+c['window']-streak)
        thought=dict(temperature=c.get('thought_anchor',.6),presence_penalty=c.get('thought_presence_anchor',0.),top_p=.95,top_k=20)
        action=dict(temperature=c.get('action_anchor',.6),presence_penalty=c.get('action_presence_anchor',0.),top_p=.95,top_k=20)
        if state.get('active'):
            if state.get('active_error_kind')=='precision':
                action['temperature']=c['precision']
            else:
                strength=state['pressure'] if c['adaptive'] and self.mode!='constant_intensity' else 1.
                thought['temperature']+=c['delta']*strength
                thought['presence_penalty']+=c['presence']*strength
        for phase in [thought,action]:
            for key in ['top_p','top_k']:
                if 'support532_'+key in c:
                    phase[key]=c['support532_'+key]
        if c.get('single_call_recovery532') and state.get('active'):
            if state.get('active_error_kind')=='precision':
                thought=copy.deepcopy(action)
            else:
                action=copy.deepcopy(thought)
        if self.mode=='temperature_only':
            thought['presence_penalty']=c.get('thought_presence_anchor',0.)
            action['presence_penalty']=c.get('action_presence_anchor',0.)
        elif self.mode=='presence_only':
            thought['temperature']=c.get('thought_anchor',.6)
            action['temperature']=c.get('action_anchor',.6)
        state.update(search_only_cycles=streak,search_only_recovery=search,controller_revision='matched_gate616')
        p.update(thought_parameters=thought,action_parameters=action,
                 split=thought!=action,thought_stage='matched_gate616',action_stage='matched_gate616')
        return p
