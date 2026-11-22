"""Sentry-inspired detector controls, not a reproduction of Sentry's playbook.

The sampling recipe is frozen to round375; only the detector changes. Public
observations are used, never official grades. Judge calls are separately billed.
"""
from collections import deque
from dataclasses import replace
import json
import re

from power_agent.progress_sampling_round355 import ProgressController as OriginalController, RECIPES, failure_kind

BASELINES = ('baseline_recent_window5', 'baseline_normalized_cycle5', 'baseline_sentry_gate5')
for name in BASELINES:
    RECIPES[name] = replace(RECIPES['typed_adaptive_stall'])


def normalize(text):
    text = re.sub(r'\x1b\[[0-9;]*[A-Za-z]', '', str(text))
    text = re.sub(r'\b\d{4}-\d\d-\d\d[T ][\d:.]+Z?\b', '<timestamp>', text)
    text = re.sub(r'\b(?:elapsed|duration)\s*[:=]?\s*\d+(?:\.\d+)?\s*(?:ms|s|seconds)\b', '<duration>', text, flags=re.I)
    return '\n'.join(' '.join(line.split()) for line in text.splitlines() if line.strip())


class StallBaselineController(OriginalController):
    def __init__(self, name):
        super().__init__(name)
        self.recent = deque(maxlen=5)
        self.needs_judge = False
        self.last_public_kind = None
        self.last_judged_turn = 0

    def _apply(self, kind, repeated, original_public_error, **extra):
        trigger = kind is not None
        self.remaining = self.recipe.window if trigger else max(0, self.remaining-1)
        if trigger:
            self.active_kind = kind
        elif not self.remaining:
            self.active_kind = None
        self.pressure = min(1., self.pressure+.35) if trigger else self.pressure*.5
        self.last = dict(public_error=self.last_public_kind is not None,
                         original_public_error=bool(original_public_error),
                         detected_error_kind=self.last_public_kind, active_error_kind=self.active_kind,
                         repeated_action_output=repeated, active=bool(self.remaining),
                         pressure=self.pressure, remaining=self.remaining, public_turn=self.turns,
                         detector=self.name, recent_window=5, **extra)
        return dict(self.last)

    def observe(self, public_error, commands, output, public_delta=None):
        if self.name not in BASELINES:
            return super().observe(public_error, commands, output, public_delta)
        self.turns += 1
        visible = output if public_delta is None else public_delta
        self.last_public_kind = failure_kind(visible, public_error)
        action = tuple(c for c in commands if c.strip())
        norm_action = tuple(normalize(c) for c in action)
        norm_output = normalize(visible)
        row = dict(action=action, output=visible, norm_action=norm_action, norm_output=norm_output,
                   error_kind=self.last_public_kind)
        previous = list(self.recent)[-4:]  # Five-cycle window includes this cycle.
        exact = bool(action) and any((r['action'],r['output'])==(action,visible) for r in previous)
        seen_lines = {line for r in previous for line in r['norm_output'].splitlines()}
        new_information = bool(set(norm_output.splitlines())-seen_lines)
        approximate = bool(action) and not new_information and any(r['norm_action']==norm_action for r in previous)
        sequence = [(r['norm_action'],r['norm_output']) for r in previous]+[(norm_action,norm_output)]
        cycle = len(sequence)>=4 and sequence[-2:]==sequence[-4:-2] and sequence[-1]!=sequence[-2]
        repeated = exact if self.name=='baseline_recent_window5' else approximate or cycle
        self.recent.append(row)
        suspicion = (repeated or sum(r['norm_action']==norm_action for r in previous)>=1 or
                     self.last_public_kind is not None and any(r['error_kind']==self.last_public_kind for r in previous) or
                     not action and any(not r['action'] for r in previous))
        self.needs_judge = (self.name=='baseline_sentry_gate5' and
                            (suspicion or self.turns%5==0) and self.last_judged_turn!=self.turns)
        # The LLM control must await evidence, rather than silently inheriting
        # the heuristic's loop verdict when the judge fails or disagrees.
        kind = ('loop' if repeated and self.name!='baseline_sentry_gate5' else self.last_public_kind)
        return self._apply(kind,repeated,public_error,new_information=new_information,
                           cycle_detected=cycle,judge_pending=self.needs_judge)

    def judge_input(self, objective, trajectory=None):
        visible=[]
        for message in (trajectory or [])[-15:]:
            content=message.get('content','')
            if isinstance(content,list):
                content='\n'.join(p.get('text','') for p in content if p.get('type')=='text')
            visible.append(dict(role=message.get('role'),content=str(content)[-4000:],
                                tool_calls=str(message.get('tool_calls',[]))[-2000:]))
        return dict(task_objective=str(objective)[:12000],
                    recent_cycles=[dict(actions=r['action'],observation=str(r['output'])[-4000:],
                                        reasoning=r.get('reasoning',''),plan=r.get('plan','')) for r in self.recent],
                    recent_reasoning_actions=visible)

    def accept_judgment(self, result):
        self.needs_judge = False
        self.last_judged_turn = self.turns
        kind = result.get('kind')
        allowed = {'none','loop','planning_stall','over_exploration','termination_miscalibration'}
        if kind not in allowed or kind!='none' and not str(result.get('evidence','')).strip():
            self.last.update(judge_pending=False,judge_valid=False)
            return
        self.last.update(judge_pending=False,judge_valid=True,judge_kind=kind,
                         judge_evidence=str(result.get('evidence',''))[:1200])
        if kind!='none':
            # One observation contributes to pressure once, even if a judge
            # confirms an error already detected in the public tool result.
            if self.last_public_kind is None:
                self.pressure=min(1.,self.pressure+.35)
            self.active_kind=kind
            self.remaining=self.recipe.window
            self.last.update(active=True,active_error_kind=kind,pressure=self.pressure,remaining=self.remaining)

    def parameters(self, thinking):
        if self.name in BASELINES and self.remaining and self.active_kind in ('over_exploration','termination_miscalibration'):
            params=dict(temperature=.8,presence_penalty=.25,top_p=.95,top_k=20)
            return params, 'baseline_focus_'+('thought' if thinking else 'action')
        return super().parameters(thinking)


DETECTOR_PROMPT = '''Diagnose the LOCAL progress of a tool-using agent from public evidence.
Do not predict final success, use hidden rewards, or invent missing observations.
Normal retries, monitoring a changing process, and repeated tests with improved results are not loops.
Classify: none; loop (repeated unproductive behavior with no new information);
planning_stall (plans are restated without a concrete useful action);
over_exploration (observed evidence is sufficient for a concrete next step but broad search continues);
termination_miscalibration (visible objective requirements are unfinished at stopping, or activity continues after visible completion).
Return JSON only: {"kind": "...", "evidence": "specific local observations"}.
If evidence is insufficient, return kind none. This call supplies a detector verdict only, not repair advice.'''


async def judge(controller, objective, call, trajectory=None):
    payload=dict(messages=[dict(role='system',content=DETECTOR_PROMPT),
                           dict(role='user',content=json.dumps(controller.judge_input(objective,trajectory),ensure_ascii=False))],
                 temperature=0.,max_tokens=384,chat_template_kwargs=dict(enable_thinking=False))
    data=await call(payload)
    text=(data['choices'][0]['message'].get('content') or '').strip()
    if text.startswith('```'):
        text='\n'.join(text.splitlines()[1:-1])
    try:
        result=json.loads(text)
    except ValueError:
        result={}
    if not isinstance(result,dict):result={}
    controller.accept_judgment(result)
    return dict(verdict=result,usage=data.get('usage',{}),state=dict(controller.last))


async def terminal_judge(agent):
    controller=agent._llm.progress_controller
    if not getattr(controller,'needs_judge',False):return
    llm=agent._llm
    async def call(body):
        from power_agent.native_request_slots_round348 import native_request_slot
        cap=llm.returned_budget.allowance(384)
        if cap<=0:raise RuntimeError('No remaining output budget for baseline detector')
        # Use the same instrumented HTTP client as the actor, so the existing
        # physical-RPC meter includes this auxiliary call and its real usage.
        payload=dict(body,model=llm.model_name,max_tokens=cap,response_format=dict(type='json_object'))
        async with native_request_slot(llm.api_base, f'baseline-detector-{__import__("os").getpid()}',controller.turns):
            response=await llm._client.post(llm.api_base+'/v1/chat/completions',json=payload,timeout=60)
            response.raise_for_status()
            data=response.json()
        llm.returned_budget.charge(data['usage']['completion_tokens'])
        return data
    record=await judge(controller,agent._stall_objective,call)
    agent._event('baseline_detector',**record)
