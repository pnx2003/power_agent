"""ClawArena exploration/focus alternatives with recent public-progress evidence."""
from collections import deque
from dataclasses import dataclass
import re

from power_agent.progress_sampling_round355 import (
    Recipe as OriginalRecipe, ProgressController as OriginalController, failure_kind,
)
from power_agent.gated_recovery_round384 import loop_eligible


@dataclass(frozen=True)
class ClawRecipe(OriginalRecipe):
    claw_variant: str = ''


VARIANTS = ('claw_focus386', 'claw_temperature386', 'claw_loop_escape386',
            'claw_loop_focus386', 'claw_precision386')


def register(recipes):
    for name in VARIANTS:
        recipes[name] = ClawRecipe(claw_variant=name, feedback_mode='expanded',
                                   window=1, action_mode='base')


def normalized(text):
    text = re.sub(r'\b\d{4}-\d\d-\d\d[T ][\d:.]+Z?\b', '<time>', text)
    return '\n'.join(' '.join(line.split()) for line in text.splitlines() if line.strip())


class ClawController(OriginalController):
    def __init__(self, name):
        super().__init__(name)
        self.recent = deque(maxlen=5)
        self.failure_streak = 0
        self.previous_eligible = False

    def observe(self, public_error, commands, output, public_delta=None):
        variant = getattr(self.recipe, 'claw_variant', '')
        if not variant:
            return super().observe(public_error, commands, output, public_delta)
        self.turns += 1
        visible = output if public_delta is None else public_delta
        kind = failure_kind(visible, public_error)
        self.failure_streak = self.failure_streak + 1 if kind else 0
        cycle = (tuple(normalized(c) for c in commands if c.strip()), normalized(visible))
        sequence = list(self.recent)+[cycle]
        previous_lines = {line for _, text in self.recent for line in text.splitlines()}
        new_information = bool(set(cycle[1].splitlines())-previous_lines)
        consecutive = len(sequence) >= 3 and sequence[-1] == sequence[-2] == sequence[-3]
        alternating = (len(sequence) >= 4 and sequence[-2:] == sequence[-4:-2]
                       and sequence[-1] != sequence[-2])
        loop = bool(cycle[0] and cycle[1] and loop_eligible(commands)
                    and not new_information and (consecutive or alternating))
        self.recent.append(cycle)
        if variant == 'claw_precision386':
            eligible = kind == 'precision'
        elif variant in ('claw_loop_escape386', 'claw_loop_focus386'):
            eligible = loop
        else:
            eligible = self.failure_streak >= 2 or loop
        trigger = eligible and not self.previous_eligible
        self.previous_eligible = eligible
        self.remaining = int(trigger)
        self.active_kind = ('loop' if loop else kind) if trigger else None
        self.last = dict(public_error=bool(kind), original_public_error=bool(public_error),
                         detected_error_kind=kind, active_error_kind=self.active_kind,
                         repeated_action_output=loop, occurrences=0, active=trigger,
                         pressure=0., remaining=self.remaining, public_turn=self.turns,
                         failure_streak=self.failure_streak, claw_variant=variant,
                         new_information=new_information, alternating_cycle=alternating,
                         trigger=trigger)
        return dict(self.last)

    def parameters(self, thinking):
        variant = getattr(self.recipe, 'claw_variant', '')
        if not variant:
            return super().parameters(thinking)
        params = dict(temperature=1., presence_penalty=.5, top_p=.95, top_k=20)
        if not self.remaining:
            return params, 'fixed_explore'
        if variant in ('claw_focus386', 'claw_loop_focus386'):
            return (dict(params, temperature=.85, presence_penalty=.25), 'recovery_thought') if thinking else (
                dict(params, temperature=.8, presence_penalty=0.), 'recovery_action_precision')
        if variant == 'claw_precision386':
            return (params, 'repair_thought_base') if thinking else (
                dict(params, temperature=.7, presence_penalty=0.), 'repair_action_precision')
        if thinking:
            temperature = 1.15 if variant == 'claw_loop_escape386' else 1.1
            return dict(params, temperature=temperature), 'recovery_thought'
        return params, 'recovery_action_base'
