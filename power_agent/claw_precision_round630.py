"""Separate Claw interface repair from exploratory recovery in a new variant."""
import json

from power_agent.clawarena_feedback_signal_round309 import _strings


PRECISION_PREFIXES = (
    'forbidden:', 'file not found:', 'not a file:', 'unknown tool:',
    'read error:', 'write error:', 'edit error:', 'tool error:',
    'CreateSubagent error:', 'RunSubagent error:',
    'InspectSubagent error:', 'ListSubagents error:',
)


def interface_error(messages):
    last = max((i for i,m in enumerate(messages) if m.get('role')=='assistant'),default=-1)
    # Only direct tool returns are classified here. Quoted failures in returned
    # documents and specialist transcripts keep the original controller behavior.
    return any(text.lstrip().startswith(PRECISION_PREFIXES)
               for message in messages[last+1:] if message.get('role')=='tool'
               for text in _strings(message.get('content','')))


class Adapter:
    def __init__(self, original):
        self.original = original
        self.recipe = original.recipe
        self.precision = {}

    def plan(self, messages):
        plan = self.original.plan(messages)
        root = next((m.get('content') for m in messages if m.get('role')=='user'),None)
        key = json.dumps(root,ensure_ascii=False,sort_keys=True)
        state = plan['state']
        if plan.get('observed_new_public_cycle'):
            if state.get('public_error'):
                self.precision[key] = interface_error(messages) or state.get('detected_error_kind')=='precision'
            elif not state.get('active'):
                self.precision[key] = False
        if state.get('active') and self.precision.get(key,False):
            thought = dict(plan['thought_parameters'],temperature=self.recipe.thought_temperature,
                           presence_penalty=self.recipe.thought_presence)
            action = dict(plan['action_parameters'],temperature=self.recipe.precision_temperature,
                          presence_penalty=self.recipe.precision_presence)
            state = dict(state,original_detected_error_kind=state.get('detected_error_kind'),
                         active_error_kind='precision')
            if state.get('public_error'):
                state['detected_error_kind'] = 'precision'
            plan.update(thought_parameters=thought,action_parameters=action,
                thought_stage='claw_precision_thought630',action_stage='claw_precision_action630',
                split=True,state=state)
        plan['claw_precision630'] = True
        return plan
