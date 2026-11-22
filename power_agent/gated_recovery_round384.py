"""Exploratory recovery variants with bounded, confirmed public-feedback triggers."""
from dataclasses import dataclass
import json

from power_agent.progress_sampling_round355 import (
    Recipe as LegacyRecipe, ProgressController as LegacyController, failure_kind,
)


@dataclass(frozen=True)
class GatedRecipe(LegacyRecipe):
    variant: str = ''


VARIANTS = {
    'confirm_mild384': dict(errors=2, loops=3, temperature=1.1, presence=.75),
    'single_mild384': dict(errors=1, loops=0, temperature=1.05, presence=.6),
    'action_release384': dict(errors=2, loops=3, temperature=1., presence=.5),
    'cool_confirm384': dict(errors=2, loops=3, temperature=1., presence=.6),
}


def register(recipes):
    for name in VARIANTS:
        cool = name == 'cool_confirm384'
        recipes[name] = GatedRecipe(
            variant=name, feedback_mode='expanded', window=1, action_mode='base',
            thought_temperature=.8 if cool else 1., action_temperature=.8 if cool else 1.,
            action_presence=0. if name == 'action_release384' else .5,
        )


READ_ONLY = {'read', 'glob', 'grep', 'taskoutput', 'task_output', 'wait', 'list', 'ls'}


def loop_eligible(commands):
    """Repeated successful reads/polls are not evidence of a stuck editing action."""
    for command in commands:
        try:
            name = json.loads(command).get('name', '').lower()
        except (ValueError, AttributeError):
            name = ''
        if command.strip() and name not in READ_ONLY:
            return True
    return False


class GatedController(LegacyController):
    def __init__(self, name):
        super().__init__(name)
        self.failure_streak = 0
        self.repeat_streak = 0
        self.previous_cycle = None
        self.previous_failed = False

    def observe(self, public_error, commands, output, public_delta=None):
        variant = getattr(self.recipe, 'variant', '')
        if not variant:
            return super().observe(public_error, commands, output, public_delta)
        self.turns += 1
        kind = failure_kind(output if public_delta is None else public_delta, public_error)
        failed = kind is not None
        self.failure_streak = self.failure_streak + 1 if failed else 0
        cycle = (tuple(c for c in commands if c.strip()), output)
        self.repeat_streak = self.repeat_streak + 1 if cycle == self.previous_cycle else 1
        self.previous_cycle = cycle
        config = VARIANTS[variant]
        repeated = bool(config['loops'] and self.repeat_streak >= config['loops']
                        and loop_eligible(commands) and output.strip())
        eligible = self.failure_streak >= config['errors'] or repeated
        # Give one pulse per failure episode. A clean cycle ends recovery immediately.
        trigger = eligible and not self.previous_failed
        self.previous_failed = eligible
        self.remaining = int(trigger)
        self.active_kind = ('loop' if repeated else kind) if trigger else None
        self.last = dict(public_error=failed, original_public_error=bool(public_error),
                         detected_error_kind=kind, active_error_kind=self.active_kind,
                         repeated_action_output=repeated, occurrences=self.repeat_streak,
                         active=trigger, pressure=0., remaining=self.remaining,
                         public_turn=self.turns, failure_streak=self.failure_streak,
                         variant=variant, trigger=trigger)
        return dict(self.last)

    def parameters(self, thinking):
        variant = getattr(self.recipe, 'variant', '')
        if not variant:
            return super().parameters(thinking)
        params = dict(temperature=self.recipe.thought_temperature if thinking else self.recipe.action_temperature,
                      presence_penalty=self.recipe.thought_presence if thinking else self.recipe.action_presence,
                      top_p=.95, top_k=20)
        # action_release changes action presence only after a confirmed stall.
        if variant == 'action_release384' and not self.remaining:
            params['presence_penalty'] = .5
        if not self.remaining:
            return params, 'fixed_explore'
        if thinking:
            config = VARIANTS[variant]
            return dict(params, temperature=config['temperature'], presence_penalty=config['presence']), 'recovery_thought'
        return params, 'recovery_action_base'
