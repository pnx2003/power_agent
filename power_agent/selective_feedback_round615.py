"""Bound recovery to actionable public failures; never consume verifier rewards."""
import copy
from dataclasses import replace
import json
import re

INFRASTRUCTURE = re.compile(r'connection (?:reset|refused)|rate limit|HTTP\s*(?:429|50[0234])|download.{0,80}(?:failed|timed out)', re.I)


def controller_class(parent, config):
    class SelectiveController(parent):
        def __init__(self, name):
            super().__init__(name)
            self.error_streak615 = 0
            self.previous615 = None
            self.repeat615 = 0

        def observe(self, public_error, commands, output, public_delta=None, kind_override=None):
            prior_pressure, prior_kind, prior_remaining = self.pressure, self.active_kind, self.remaining
            state = super().observe(public_error, commands, output, public_delta)
            kind = kind_override or state.get('detected_error_kind')
            text = output if public_delta is None else public_delta
            infrastructure = kind == 'service' or bool(INFRASTRUCTURE.search(text))
            self.error_streak615 = self.error_streak615 + 1 if kind and not infrastructure else 0
            signature = (tuple(commands), output)
            self.repeat615 = self.repeat615 + 1 if commands and signature == self.previous615 else 1
            self.previous615 = signature
            error_trigger = bool(self.recipe.errors and not infrastructure and
                                 (kind == 'precision' or kind and self.error_streak615 >= config.get('error_streak', 2)))
            loop_trigger = bool(self.recipe.loops and not infrastructure and commands and self.repeat615 >= config.get('loop_repeats', 2))
            trigger = error_trigger or loop_trigger
            self.remaining = self.recipe.window if trigger else max(0, prior_remaining - 1)
            self.pressure = min(1., prior_pressure + .35) if trigger else prior_pressure * .5
            if not self.recipe.adaptive and self.remaining:
                self.pressure = 1.
            self.active_kind = ('precision' if kind == 'precision' and error_trigger else 'loop' if loop_trigger else kind) if trigger else prior_kind if self.remaining else None
            self.last = dict(state, active=bool(self.remaining), remaining=self.remaining,
                             pressure=self.pressure, active_error_kind=self.active_kind,
                             repeated_action_output=loop_trigger, occurrences=self.repeat615,
                             selective_error_trigger=error_trigger, selective_loop_trigger=loop_trigger,
                             infrastructure_suppressed=infrastructure, error_streak=self.error_streak615,
                             controller_revision='selective615')
            return dict(self.last)

        def parameters(self, thinking):
            if 'thought_anchor' not in config:
                return super().parameters(thinking)
            anchor = config['thought_anchor'] if thinking else config.get('action_anchor', config['thought_anchor'])
            value = dict(temperature=anchor, presence_penalty=0., top_p=.95, top_k=20)
            if self.remaining:
                strength = self.pressure if self.recipe.adaptive else 1.
                if self.active_kind == 'precision':
                    if not thinking:
                        value['temperature'] = config.get('precision', .4)
                elif thinking:
                    value['temperature'] += config.get('delta', .35) * strength
                    value['presence_penalty'] += config.get('presence', .25) * strength
                else:
                    value['temperature'] = max(.15, anchor - config.get('action_cooling', .1) * strength)
            return value, 'selective615_active' if self.remaining else 'selective615_nominal'
    return SelectiveController


class Channels:
    def __init__(self, base, mode, anchors):
        self.base, self.mode, self.anchors = base, mode, anchors

    def __getattr__(self, key):
        return getattr(self.base, key)

    def plan(self, messages):
        plan = self.base.plan(messages)
        if self.mode in ('temperature_only', 'presence_only'):
            field = 'presence_penalty' if self.mode == 'temperature_only' else 'temperature'
            for phase in ['thought', 'action']:
                plan[phase + '_parameters'][field] = self.anchors[phase][field]
        plan['split'] = plan['thought_parameters'] != plan['action_parameters']
        plan['selective_ablation615'] = self.mode
        return plan


class Automation:
    def __init__(self, config, mode='main'):
        from power_agent.progress_sampling_round355 import ProgressController, Recipe
        self.controller_type = controller_class(ProgressController, config)
        self.config, self.mode = config, mode
        self.recipe = Recipe(errors=mode != 'no_error', loops=mode != 'no_loop',
                             window=config['window'], adaptive=mode != 'constant_intensity',
                             feedback_mode='typed', action_mode='base')

    def plan(self, messages):
        from power_agent.automationbench_feedback_round468 import decode, failure
        c = self.config
        controller = self.controller_type('typed_adaptive_stall')
        controller.recipe = self.recipe
        seen = set()
        for index, message in enumerate(messages):
            if message.get('role') != 'assistant' or not message.get('tool_calls'):
                continue
            calls = [decode(x) for x in message['tool_calls']]
            identity = tuple(x.get('id') for x in calls if isinstance(x, dict))
            if identity in seen:
                continue
            following = []
            for item in messages[index + 1:]:
                if item.get('role') != 'tool':
                    break
                following.append(item)
            if not following:
                continue
            seen.add(identity)
            failures = [failure(x.get('content')) for x in following]
            kind = 'precision' if 'precision' in failures else 'logical' if 'logical' in failures else 'service' if 'service' in failures else None
            output = json.dumps([decode(x.get('content')) for x in following], sort_keys=True, ensure_ascii=False)
            commands = [json.dumps(x.get('function', x), sort_keys=True, ensure_ascii=False) for x in calls if isinstance(x, dict)]
            controller.observe(bool(kind), commands, output, kind_override=kind)
        state = dict(controller.last)
        thought = dict(temperature=c.get('thought_anchor', .6), presence_penalty=0., top_p=.95, top_k=20)
        action = dict(thought, temperature=c.get('action_anchor', .6))
        anchors = dict(thought=copy.deepcopy(thought), action=copy.deepcopy(action))
        if state.get('active'):
            if state.get('active_error_kind') == 'precision':
                action['temperature'] = c.get('precision', .4)
            else:
                strength = state['pressure'] if self.recipe.adaptive else 1.
                thought['temperature'] += c.get('delta', .35) * strength
                thought['presence_penalty'] += c.get('presence', .25) * strength
                action['temperature'] = max(.15, action['temperature'] - c.get('action_cooling', .1) * strength)
        if self.mode in ('temperature_only', 'presence_only'):
            field = 'presence_penalty' if self.mode == 'temperature_only' else 'temperature'
            thought[field], action[field] = anchors['thought'][field], anchors['action'][field]
        return dict(thought_parameters=thought, action_parameters=action,
                    thought_stage='selective615', action_stage='selective615',
                    split=thought != action, state=state, observed_new_public_cycle=bool(seen),
                    verifier_feedback_used=False, selective_ablation615=self.mode)


def install_gateway(host, job):
    config = job.get('selective_feedback615')
    if not config:
        return
    mode = job.get('selective_ablation615', 'main')
    if job.get('evaluation_benchmark', job['benchmark']) == 'automationbench':
        host.progress_adapter = Automation(config, mode)
        return
    import power_agent.clawarena_progress_round371 as progress
    progress.ProgressController = controller_class(progress.ProgressController, config)
    adapter = host.progress_adapter
    claw = getattr(adapter, 'controller', adapter)
    recipe = claw.recipe
    claw.recipe = replace(recipe, errors=mode != 'no_error', loops=mode != 'no_loop',
                          adaptive=mode != 'constant_intensity', window=config['window'])
    if hasattr(adapter, 'config'):
        adapter.config.update({k:v for k,v in config.items() if k in ['window', 'delta', 'presence', 'action_cooling', 'precision', 'thought_anchor', 'action_anchor']})
        anchors = {p:dict(temperature=adapter.config.get(p + '_anchor', .6), presence_penalty=adapter.config.get(p + '_presence_anchor', 0.)) for p in ['thought', 'action']}
    else:
        anchors = {p:dict(temperature=getattr(claw.recipe, p + '_temperature'), presence_penalty=getattr(claw.recipe, p + '_presence')) for p in ['thought', 'action']}
    host.progress_adapter = Channels(adapter, mode, anchors)
