"""Public trajectory capture for offline, disjoint monitor calibration."""
import json
import time
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'third_party/paper_baselines_round400/sentinel'))

from power_agent.sentry_chat_round400 import cycles_from_messages


class PublicTrace:
    def __init__(self,objective,path):
        self.objective,self.path=objective,path
        self.seen=0;self.steps=[];self.tokens=0;self.after=None

    def observe(self,messages):
        from derail.telemetry.events import make_tool_event
        from derail.preconditions import error_shaped
        cycles=cycles_from_messages(messages)
        for cycle in cycles[self.seen:]:
            results={m.get('tool_call_id'):m.get('content','') for m in cycle.observation if m.get('role')=='tool'}
            events=[]
            calls=cycle.action if isinstance(cycle.action,list) else []
            if not calls and isinstance(cycle.action,str):
                try:
                    value=json.loads(cycle.action)
                    calls=[dict(function=dict(name='terminal_execute',arguments=c)) for c in value.get('commands',[])]
                except ValueError:pass
            for call in calls:
                function=call['function'];arguments=function.get('arguments',{})
                if isinstance(arguments,str):arguments=json.loads(arguments)
                events.append(make_tool_event(function['name'],arguments,str(results.get(call.get('id'),
                    json.dumps(cycle.observation,ensure_ascii=False))),
                                               is_error=False,call_id=call.get('id'),source='live_external'))
            self.steps.append(dict(text=cycle.reasoning,action='tool_call' if events else 'synthesis',
                task=str(self.objective),schema=5,tool_events=events,
                error=any(error_shaped(str(m.get('content',''))) for m in cycle.observation),
                output_tokens=self.tokens,token_logprobs=[],logprobs_available=False,
                latency_s=max(.001,time.monotonic()-self.after) if self.after else .001))
        self.seen=len(cycles)
        self.path.parent.mkdir(parents=True,exist_ok=True)
        self.path.write_text(json.dumps(self.steps,ensure_ascii=False))

    def replied(self,result):
        self.after=time.monotonic();self.tokens=result['usage']['completion_tokens']
