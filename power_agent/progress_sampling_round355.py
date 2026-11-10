"""Public-feedback sampling controllers anchored to fixed T1 / presence .5.

These are exploratory candidates, not claims of improved task performance.
The controller never reads verifier rewards or changes prompts or budgets.
"""
from collections import Counter
from dataclasses import dataclass
import re


PRECISION_ERROR = re.compile(
    r'^\s*(?:[^\n:]+:\d+(?::\d+)?:\s*(?:fatal\s+)?error:|fatal:\s+|'
    r'make(?:\[\d+\])?:\s+\*\*\*.*(?:Error|Stop)|'
    r'(?:SyntaxError|IndentationError|ModuleNotFoundError|FileNotFoundError):|'
    r'(?:bash|sh|/bin/(?:ba)?sh):.*(?:not found|syntax error))', re.MULTILINE)
LOGICAL_ERROR = re.compile(
    r'^\s*(?:AssertionError:|E\s+(?:AssertionError|assert\s)|FAILED(?:\s|$)|'
    r'FAIL:\s+|panic:|thread .+ panicked at)', re.MULTILINE)


def failure_kind(public_delta, original_error=False):
    if LOGICAL_ERROR.search(public_delta):return 'logical'
    if PRECISION_ERROR.search(public_delta):return 'precision'
    return 'runtime' if original_error else None


@dataclass(frozen=True)
class Recipe:
    errors: bool = True
    loops: bool = False
    window: int = 1
    temperature: float = 1.2
    presence: float = 1.
    action_mode: str = 'hot'
    adaptive: bool = False
    always_split: bool = False
    thought_temperature: float = 1.
    thought_presence: float = .5
    action_temperature: float = 1.
    action_presence: float = .5
    feedback_mode: str = 'legacy'
    precision_temperature: float = .8
    precision_presence: float = .25


RECIPES = {
    'fixed_explore': Recipe(errors=False),
    'pulse_mild': Recipe(temperature=1.1, presence=.75),
    'pulse_strong': Recipe(),
    'sticky_error': Recipe(window=2),
    'thought_recovery': Recipe(window=2, action_mode='base'),
    'loop_escape': Recipe(errors=False, loops=True, window=2),
    'error_loop': Recipe(loops=True, window=2),
    'adaptive_stall': Recipe(loops=True, window=2, adaptive=True),
    'precision_recovery': Recipe(loops=True, window=2, action_mode='cool'),
    'presence_pulse': Recipe(temperature=1., presence=1.),
    'temperature_pulse': Recipe(temperature=1.2, presence=.5),
    'cool_error': Recipe(temperature=.8, presence=.5),
    'adaptive_precision': Recipe(loops=True, window=2, adaptive=True, action_mode='cool'),
    'sticky3_error_loop': Recipe(loops=True, window=3),
    'strong_loop': Recipe(errors=False, loops=True, window=2, temperature=1.3, presence=1.25),
    'persistent_thought': Recipe(loops=True, window=3, action_mode='base'),
    'loop_precision': Recipe(errors=False, loops=True, window=2, action_mode='cool'),
    'split_fixed_control': Recipe(errors=False, always_split=True),
    'action_presence0': Recipe(errors=False, always_split=True, action_presence=0.),
    'action_presence025': Recipe(errors=False, always_split=True, action_presence=.25),
    'action_cool_presence0': Recipe(errors=False, always_split=True, action_temperature=.8, action_presence=0.),
    'action_cool_presence025': Recipe(errors=False, always_split=True, action_temperature=.8, action_presence=.25),
    'thought_t11_action0': Recipe(errors=False, always_split=True, thought_temperature=1.1, action_presence=0.),
    'thought_p075_action0': Recipe(errors=False, always_split=True, thought_presence=.75, action_presence=0.),
    'progress_thought_action0': Recipe(loops=True, window=2, action_mode='base', always_split=True, action_presence=0.),
}

# Equal-budget static controls; the completed T1/presence.5 control is reused.
for _temperature, _presence in [(.8,.25),(.8,.5),(1.,.25),(1.,.75),(1.,1.),(1.2,.25),(1.2,.5),(1.2,.75)]:
    _name = f'fixed_t{round(_temperature*100):03}_p{round(_presence*100):03}'
    RECIPES[_name] = Recipe(errors=False, thought_temperature=_temperature,
                           action_temperature=_temperature, thought_presence=_presence,
                           action_presence=_presence)

RECIPES.update({
    'ablate_error_types': Recipe(feedback_mode='expanded', loops=True, window=2, action_mode='base', adaptive=True),
    'ablate_adaptive_strength': Recipe(feedback_mode='typed', loops=True, window=2, action_mode='base'),
    'ablate_precision_action': Recipe(feedback_mode='typed', loops=True, window=2, action_mode='base', adaptive=True,
                                    precision_temperature=1., precision_presence=.5),
    'expanded_pulse': Recipe(feedback_mode='expanded'),
    'expanded_thought': Recipe(feedback_mode='expanded', window=2, action_mode='base'),
    'typed_precision06': Recipe(feedback_mode='typed', loops=True, window=2, action_mode='base',
                                precision_temperature=.6, precision_presence=0.),
    'typed_precision08': Recipe(feedback_mode='typed', loops=True, window=2, action_mode='base'),
    'typed_mild_thought': Recipe(feedback_mode='typed', loops=True, window=2, action_mode='base',
                                temperature=1.1, presence=.75),
    'typed_adaptive_stall': Recipe(feedback_mode='typed', loops=True, window=2, action_mode='base',adaptive=True),
    'expanded_precision_recovery': Recipe(feedback_mode='expanded',loops=True,window=2,action_mode='cool'),
    'typed_no_loop': Recipe(feedback_mode='typed',window=2,action_mode='base'),
    # Round370: isolate the default temperature from the feedback mechanism.
    # Each recipe differs from its existing T1 counterpart only in the base T.
    'cool_anchor_thought': Recipe(window=2,action_mode='base',thought_temperature=.8,action_temperature=.8),
    'cool_anchor_typed': Recipe(feedback_mode='typed',loops=True,window=2,action_mode='base',adaptive=True,
                                thought_temperature=.8,action_temperature=.8),
})


class ProgressController:
    def __init__(self, name):
        self.name = name
        self.recipe = RECIPES[name]
        self.remaining = 0
        self.pressure = 0.
        self.action_outputs = Counter()
        self.turns = 0
        self.active_kind = None
        self.last = dict(public_error=False, repeated_action_output=False,
                         active=False, pressure=0., remaining=0)

    def observe(self, public_error, commands, output, public_delta=None):
        """Consume an executed action and public output, once per real turn."""
        self.turns += 1
        signature = tuple(c for c in commands if c.strip())
        occurrences = 0
        if signature:
            key = (signature, output)
            self.action_outputs[key] += 1
            occurrences = self.action_outputs[key]
        repeated = occurrences >= 2
        kind = failure_kind(output if public_delta is None else public_delta, public_error)
        detected_error = bool(public_error) if self.recipe.feedback_mode=='legacy' else kind is not None
        trigger = ((self.recipe.errors and detected_error) or
                   (self.recipe.loops and repeated))
        self.remaining = self.recipe.window if trigger else max(0, self.remaining - 1)
        if trigger:self.active_kind = 'loop' if self.recipe.loops and repeated else kind
        elif not self.remaining:self.active_kind = None
        # Repeated visible failures accumulate; a clean cycle decays pressure.
        self.pressure = min(1., self.pressure + .35) if trigger else self.pressure * .5
        self.last = dict(public_error=detected_error, original_public_error=bool(public_error),
                         detected_error_kind=kind, active_error_kind=self.active_kind, repeated_action_output=repeated,
                         occurrences=occurrences, active=self.remaining > 0,
                         pressure=self.pressure, remaining=self.remaining,
                         public_turn=self.turns)
        return dict(self.last)

    def parameters(self, thinking):
        params = dict(temperature=self.recipe.thought_temperature if thinking else self.recipe.action_temperature,
                      presence_penalty=self.recipe.thought_presence if thinking else self.recipe.action_presence,
                      top_p=.95, top_k=20)
        if not self.remaining:
            return params, 'fixed_explore'
        recipe = self.recipe
        if recipe.feedback_mode=='typed' and self.active_kind=='precision':
            if thinking:return params, 'repair_thought_base'
            return dict(params,temperature=recipe.precision_temperature,
                        presence_penalty=recipe.precision_presence),'repair_action_precision'
        if not thinking and recipe.action_mode == 'base':
            return params, 'recovery_action_base'
        if not thinking and recipe.action_mode == 'cool':
            return dict(params, temperature=.8, presence_penalty=.25), 'recovery_action_precision'
        temperature = 1. + .25 * self.pressure if recipe.adaptive else recipe.temperature
        presence = .5 + .75 * self.pressure if recipe.adaptive else recipe.presence
        return dict(params, temperature=temperature, presence_penalty=presence), (
            'recovery_thought' if thinking else 'recovery_action')
