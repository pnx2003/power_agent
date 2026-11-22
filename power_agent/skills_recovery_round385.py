"""Small SkillsBench-specific public-error recovery variants, without reward inputs."""
from dataclasses import dataclass

from power_agent.progress_sampling_round355 import (
    Recipe as OriginalRecipe, ProgressController as OriginalController, failure_kind,
)


@dataclass(frozen=True)
class SkillsRecipe(OriginalRecipe):
    skills_variant: str = ''


VARIANTS = ('skills_confirm385', 'skills_precision385', 'skills_execution385')


def register(recipes):
    for name in VARIANTS:
        recipes[name] = SkillsRecipe(skills_variant=name, feedback_mode='expanded',
                                     errors=True, loops=False, window=1, action_mode='base')


class SkillsController(OriginalController):
    def __init__(self, name):
        super().__init__(name)
        self.failure_streak = 0
        self.was_eligible = False

    def observe(self, public_error, commands, output, public_delta=None):
        variant = getattr(self.recipe, 'skills_variant', '')
        if not variant:
            return super().observe(public_error, commands, output, public_delta)
        self.turns += 1
        kind = failure_kind(output if public_delta is None else public_delta, public_error)
        self.failure_streak = self.failure_streak + 1 if kind else 0
        precision = variant == 'skills_precision385' and kind == 'precision'
        eligible = bool(kind) and (precision or self.failure_streak >= 2)
        trigger = eligible and not self.was_eligible
        self.was_eligible = eligible
        self.remaining = int(trigger)
        self.active_kind = kind if trigger else None
        self.last = dict(public_error=bool(kind), original_public_error=bool(public_error),
                         detected_error_kind=kind, active_error_kind=self.active_kind,
                         repeated_action_output=False, occurrences=0, active=trigger,
                         pressure=0., remaining=self.remaining, public_turn=self.turns,
                         failure_streak=self.failure_streak, skills_variant=variant,
                         trigger=trigger)
        return dict(self.last)

    def parameters(self, thinking):
        variant = getattr(self.recipe, 'skills_variant', '')
        if not variant:
            return super().parameters(thinking)
        params = dict(temperature=1., presence_penalty=.5, top_p=.95, top_k=20)
        if not self.remaining:
            return params, 'fixed_explore'
        if variant == 'skills_execution385':
            return (params, 'repair_thought_base') if thinking else (
                dict(params, temperature=.9, presence_penalty=0.), 'repair_action_precision')
        if variant == 'skills_precision385' and self.active_kind == 'precision':
            return (params, 'repair_thought_base') if thinking else (
                dict(params, temperature=.8, presence_penalty=0.), 'repair_action_precision')
        return (dict(params, temperature=1.08, presence_penalty=.65), 'recovery_thought') if thinking else (
            params, 'recovery_action_base')
