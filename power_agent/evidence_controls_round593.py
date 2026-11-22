"""Frozen-controller ablations and feedback-independent episode controls."""
import copy
import json
import random
from dataclasses import replace


class SkillsAblation:
    def __init__(self, adapter, mode):
        self.adapter, self.mode = adapter, mode
        controller = adapter.controller
        if mode in ('no_error', 'matched_static'):
            controller.recipe = replace(controller.recipe, errors=False)
        if mode in ('no_loop', 'matched_static'):
            controller.recipe = replace(controller.recipe, loops=False)

    def plan(self, messages):
        plan = self.adapter.plan(messages)
        c, mode = self.adapter.config, self.mode
        if mode == 'constant_intensity' and plan['state'].get('active'):
            # Retain the trigger/window and precision branch; remove pressure scaling.
            if plan['state'].get('active_error_kind') != 'precision':
                shadow = copy.copy(self.adapter)
                class FixedPlan:
                    def plan(self, _):
                        value = copy.deepcopy(plan)
                        value['state']['pressure'] = 1.
                        return value
                shadow.controller = FixedPlan()
                changed = shadow.plan(messages)
                for key in ('thought_parameters', 'action_parameters', 'split'):
                    plan[key] = changed[key]
        if mode in ('temperature_only', 'presence_only'):
            field = 'presence_penalty' if mode == 'temperature_only' else 'temperature'
            suffix = 'presence_anchor' if mode == 'temperature_only' else 'anchor'
            for phase in ('thought', 'action'):
                plan[phase+'_parameters'][field] = c.get(phase+'_'+suffix, 0. if field == 'presence_penalty' else .6)
            plan['split'] = plan['thought_parameters'] != plan['action_parameters']
        plan['evidence_ablation593'] = mode
        return plan


class ScheduledClaw:
    def __init__(self, controller, mode, calibration, seed):
        self.controller, self.mode = controller, mode
        self.recipe = controller.recipe
        controller.recipe = replace(controller.recipe, errors=False, loops=False)
        self.calibration, self.seed, self.sessions = calibration, seed, {}
        r, length = calibration['active_fraction'], calibration['mean_episode_length']
        self.start_probability = r / (length-r*(length-1))
        self.mean_idle = length*(1-r)/r

    def plan(self, messages):
        from power_agent.progress_sampling_round355 import ProgressController
        plan = self.controller.plan(messages)
        root = next((m.get('content') for m in messages if m.get('role') == 'user'), None)
        key = json.dumps(root, ensure_ascii=False, sort_keys=True)
        if key not in self.sessions:
            rng = random.Random(str(self.seed)+':'+key)
            idle = rng.randrange(max(1, round(self.mean_idle)))
            self.sessions[key] = dict(rng=rng, episode=[], idle=idle, carry=0., pressure=0., remaining=0)
        session = self.sessions[key]
        if plan.get('observed_new_public_cycle'):
            if not session['episode']:
                if self.mode == 'random':
                    start = session['rng'].random() < self.start_probability
                else:
                    start = session['idle'] <= 0
                    if not start: session['idle'] -= 1
                if start:
                    session['episode'] = list(session['rng'].choice(self.calibration['episodes']))
            if session['episode']:
                session['remaining'] = len(session['episode'])
                session['pressure'] = session['episode'].pop(0)
                if not session['episode'] and self.mode == 'periodic':
                    gap = self.mean_idle+session['carry']
                    session['idle'], session['carry'] = int(gap), gap-int(gap)
            else:
                session['remaining'], session['pressure'] = 0, 0.
        state = dict(plan['state'], active=bool(session['remaining']), pressure=session['pressure'],
                     remaining=session['remaining'], active_error_kind='runtime' if session['remaining'] else None)
        decoder = ProgressController('typed_adaptive_stall')
        decoder.recipe, decoder.remaining = self.recipe, session['remaining']
        decoder.pressure, decoder.active_kind = session['pressure'], state['active_error_kind']
        thought, ts = decoder.parameters(True)
        action, acs = decoder.parameters(False)
        plan.update(thought_parameters=thought, action_parameters=action, thought_stage=ts, action_stage=acs,
                    state=state, split=self.recipe.always_split or self.recipe.action_mode != 'hot' and bool(decoder.remaining),
                    evidence_control593=self.mode, feedback_used_for_schedule=False)
        return plan
