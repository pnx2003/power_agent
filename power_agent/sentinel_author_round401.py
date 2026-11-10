"""Author ESN/CUSUM + grounding checkpoint + bounded repair on public traces.

The host executes requested re-gathering calls. Unknown/effectful tools keep
the author's refusal-to-cross-effects policy; no unperformed world rollback
is claimed. Calibration is fitted before evaluation and never on its tasks.
"""
import json
import pickle
import time
from pathlib import Path
import sys

SOURCE = Path(__file__).resolve().parents[1] / 'third_party/paper_baselines_round400/sentinel'
sys.path.insert(0, str(SOURCE))
from derail.intervene.checkpoint import fit_grounding_reference
from derail.intervene.effects import EffectPolicy, READ_ONLY
from derail.intervene.real_tool_rollback import compute_checkpoint_primary
from derail.intervene.repair_policy import RepairBudget, repair_message, select_rung
from derail.monitor.deployment_calibration import calibrate
from derail.telemetry.adapter import episode_from_trace
from derail.telemetry.events import make_tool_event
from derail.preconditions import error_shaped
from power_agent.sentry_chat_round400 import cycles_from_messages
from power_agent.paper_history_round455 import PublicHistory


def fit_calibration(manifest, destination, evaluation_task_ids):
    rows = json.loads(Path(manifest).read_text())
    task_ids = {row['task_id'] for row in rows}
    if task_ids & set(evaluation_task_ids):
        raise ValueError('Sentinel calibration tasks overlap the evaluation set')
    healthy = [r for r in rows if r['healthy_verified']]
    if len(healthy) < 75:
        raise ValueError(f'Author calibration requires >=75 healthy episodes, found {len(healthy)}')
    traces = [json.loads(Path(r['trace']).read_text()) for r in healthy]
    episodes = [episode_from_trace(t, str(i), extended=True, use_sentence_transformers=False)
                for i, t in enumerate(traces)]
    calibration = calibrate(episodes, seed=111)
    grounding = fit_grounding_reference([
        episode_from_trace(t, str(i), grounding=True, use_sentence_transformers=False)
        for i, t in enumerate(traces)])
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('wb') as stream:
        pickle.dump(dict(calibration=calibration, grounding=grounding,
            calibration_task_ids=sorted(task_ids)), stream)


def question_start(messages):
    """Claw starts a new task with a user turn after the previous final answer.

    Tool-result attachment user turns follow a tool message, so they remain
    inside their current task. No verifier or task score is consulted.
    """
    start = next((i for i,m in enumerate(messages) if m.get('role')=='user'), 0)
    for i, message in enumerate(messages):
        if (message.get('role')=='user' and i and
                messages[i-1].get('role')=='assistant' and
                not messages[i-1].get('tool_calls')):
            start = i
    return start


class Sentinel:
    def __init__(self, calibration_path, objective, emit, *, episode_per_question=False):
        with Path(calibration_path).open('rb') as stream:
            fitted = pickle.load(stream)
        self.calibration, self.reference = fitted['calibration'], fitted['grounding']
        self.objective, self.emit = objective, emit
        self.episode_per_question = episode_per_question
        self.episode_identity = None
        self.episode_start = 0
        self.history = PublicHistory()
        self.budget = RepairBudget()
        self._reset_episode()
        self.effects = EffectPolicy(effects={'Read':READ_ONLY, 'Glob':READ_ONLY, 'Grep':READ_ONLY,
            'read_file':READ_ONLY, 'list_dir':READ_ONLY})

    def _reset_episode(self):
        self.steps, self.boundaries = [], []
        self.seen = 0
        self.attempts = self.recovery_calls = self.recovery_tools = 0
        self.recovery_started = None
        self.last_reply_at = None
        self.last_output_tokens = 0
        self.pending_reissue = []
        self.discarded_intervals = []
        self.guidance_history = []
        self.halted = False

    def after_actor(self, tokens):
        self.last_reply_at = time.monotonic()
        self.last_output_tokens = tokens
        if self.recovery_started is not None:
            self.recovery_calls += 1

    def after_regather(self):
        # A deterministic tool re-issue spends tool calls when its result
        # arrives, but does not consume an extra model generation.
        self.last_reply_at = time.monotonic()
        self.last_output_tokens = 0

    def prepare(self, messages):
        messages,branch=self.history.reconcile(messages)
        start = question_start(messages) if self.episode_per_question else 0
        identity = (start, json.dumps(messages[start].get('content'), ensure_ascii=False)) if messages else None
        if branch or identity != self.episode_identity:
            self._reset_episode()
            self.episode_identity = identity
            self.episode_start = start
            if self.episode_per_question and messages:
                self.objective = str(messages[start].get('content',''))
            self.emit(dict(component='episode_started',start=start,branch=branch))
        episode_messages = messages[start:]
        cycles = cycles_from_messages(episode_messages)
        if len(cycles) < self.seen:
            raise RuntimeError('Sentinel requires unabridged public action/observation cycles')
        assistant_indices = [start+i for i,m in enumerate(episode_messages) if m.get('role')=='assistant']
        now = time.monotonic()
        for index, cycle in enumerate(cycles[self.seen:], start=self.seen):
            calls = cycle.action if isinstance(cycle.action,list) else []
            if not calls and isinstance(cycle.action,str):
                try:
                    value=json.loads(cycle.action)
                    calls=[dict(function=dict(name='terminal_execute',arguments=c)) for c in value.get('commands',[])]
                except ValueError:
                    calls=[]
            events=[]
            results={m.get('tool_call_id'):m.get('content','') for m in cycle.observation
                     if isinstance(m,dict) and m.get('role')=='tool'}
            for call in calls:
                function=call.get('function',{})
                arguments=function.get('arguments',{})
                if isinstance(arguments,str):arguments=json.loads(arguments)
                result=results.get(call.get('id'),json.dumps(cycle.observation,ensure_ascii=False))
                # A tool call that executed is an effect even if the command's
                # own program printed an error. Do not discard partial writes.
                events.append(make_tool_event(function['name'],arguments,str(result),is_error=False,
                                               call_id=call.get('id'),source='live_external'))
            step=dict(text=cycle.reasoning, action='tool_call' if events else 'synthesis',
                task=self.objective, schema=5, tool_events=events,
                error=any(error_shaped(str(m.get('content',''))) for m in cycle.observation),
                token_logprobs=[], logprobs_available=False, output_tokens=self.last_output_tokens,
                latency_s=max(.001,now-self.last_reply_at) if self.last_reply_at else .001)
            self.steps.append(step)
            self.boundaries.append(assistant_indices[index])
            self.recovery_tools += len(events) if self.recovery_started is not None else 0
            self.emit(dict(component='public_step',step=step))
        changed=len(cycles)>self.seen
        self.seen=len(cycles)
        if self.recovery_started is not None:
            self.halted=(self.recovery_calls>=self.budget.max_extra_model_calls or
                self.recovery_tools>=self.budget.max_extra_tool_calls or
                now-self.recovery_started>=self.budget.max_recovery_seconds)
        hint=None
        # The author's primary runner selects one checkpoint, then runs a
        # bounded live continuation. It does not repeatedly scan its retained
        # prefix and spend another attempt on the same old alarm.
        if changed and not self.halted and self.recovery_started is None:
            checkpoint=compute_checkpoint_primary(self.steps,self.calibration.monitor,self.calibration.theta,
                episode_from_trace,reference=self.reference,effects=self.effects,override=True)
            if checkpoint.outcome!='not_triggered':
                self.attempts+=1
                if self.recovery_started is None:self.recovery_started=now
                ep=episode_from_trace(self.steps,'live-repair',grounding=True,use_sentence_transformers=False)
                rung=select_rung(self.steps,ep.X,checkpoint.alarm_step,self.reference)
                hint=repair_message(rung,steps=self.steps,X=ep.X,alarm_step=checkpoint.alarm_step,
                                    reference=self.reference)
                if checkpoint.k < len(self.boundaries):
                    self.discarded_intervals.append((self.boundaries[checkpoint.k],len(messages)))
                    self.steps=self.steps[:checkpoint.k]
                    self.boundaries=self.boundaries[:checkpoint.k]
                self.pending_reissue=list(checkpoint.regenerate)
                if hint:self.guidance_history.append((len(messages),hint))
                self.emit(dict(component='author_repair',checkpoint=vars(checkpoint),rung=rung,
                               attempts=self.attempts))
        result=[]
        for index in range(len(messages)+1):
            for boundary,guidance in self.guidance_history:
                if boundary==index:result.append(dict(role='user',content=guidance))
            if index<len(messages) and not any(a<=index<b for a,b in self.discarded_intervals):
                result.append(messages[index])
        return result
