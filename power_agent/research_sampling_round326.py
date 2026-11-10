"""Frozen inference policies for the agent sampling control experiments."""
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Policy:
    fixed_temperature: float | None = None
    fixed_presence: float = 0.
    feedback: bool = True
    length: bool = True
    action_recovery: bool = False
    recovery_presence: float = .5
    random_trigger: bool = False
    length_boundary: int = 8192
    fixed_top_p: float = .95
    fixed_top_k: int = 20
    short_temperature: float = .6
    explore_temperature: float = 1.
    action_temperature: float = .6
    baseline_presence: float = 0.
    filtered_top_p: float = .95
    filtered_top_k: int = 20


POLICIES = {
    'method': Policy(),
    'fixed_base': Policy(fixed_temperature=.6),
    'fixed_general': Policy(fixed_temperature=1., fixed_presence=1.5),
    'fixed_explore': Policy(fixed_temperature=1., fixed_presence=.5),
    'recovery_only': Policy(length=False),
    'length_only': Policy(feedback=False),
    'random_trigger': Policy(feedback=False, random_trigger=True),
    'full_reply_recovery': Policy(action_recovery=True),
    'temperature_only': Policy(recovery_presence=0.),
    'method_boundary4096': Policy(length_boundary=4096),
    'method_boundary16384': Policy(length_boundary=16384),
    'fixed_native': Policy(fixed_temperature=1.,fixed_top_p=1.,fixed_top_k=-1),
    'method_explore_t08': Policy(explore_temperature=.8),
    'method_explore_t12': Policy(explore_temperature=1.2),
    'method_short_t04': Policy(short_temperature=.4),
    'method_short_t08': Policy(short_temperature=.8),
    'method_action_t04': Policy(action_temperature=.4),
    'method_action_t08': Policy(action_temperature=.8),
    'method_recovery_p025': Policy(recovery_presence=.25),
    'method_recovery_p10': Policy(recovery_presence=1.),
    'method_recovery_p15': Policy(recovery_presence=1.5),
    'method_presence_all05': Policy(baseline_presence=.5),
    'method_top_p09': Policy(filtered_top_p=.9),
    'method_top_p099': Policy(filtered_top_p=.99),
    'method_top_k40': Policy(filtered_top_k=40),
    'method_combo_t12_p10': Policy(explore_temperature=1.2,recovery_presence=1.),
    # Exploratory round340: retain exploration between error signals. The
    # 128-token boundary comes from manager trace lengths, not task rewards.
    'method_explore_first': Policy(short_temperature=1., action_temperature=1.,
        baseline_presence=.5, explore_temperature=1.2, recovery_presence=1.,
        action_recovery=True, length_boundary=128),
    'method_explore_cool_action': Policy(short_temperature=1., action_temperature=.8,
        baseline_presence=.5, explore_temperature=1.2, recovery_presence=1.,
        action_recovery=True, length_boundary=128),
    'method_explore_mild': Policy(short_temperature=1., action_temperature=1.,
        baseline_presence=.5, explore_temperature=1.1, recovery_presence=.5,
        action_recovery=True, length_boundary=128),
}

# One-factor threshold checks on the same exploration-first policy.
for _boundary in (64, 256, 1024, 8192):
    POLICIES[f'method_explore_first_b{_boundary}'] = replace(
        POLICIES['method_explore_first'], length_boundary=_boundary)

# Frozen from the completed historical Claw manager trace, not task scores.
# This control matches intervention frequency in expectation, not exactly.
RANDOM_TRIGGER_RATE = 157 / 938
BOUNDARY = 8192


def policy_for(name, overrides=None):
    """Resolve recorded per-job calibration; leave registered references intact."""
    policy = POLICIES[name]
    return replace(policy, **overrides) if overrides else policy


def recovery_for(policy, public_errors, random_draw):
    if policy.fixed_temperature is not None:
        return False
    if policy.random_trigger:
        return random_draw < RANDOM_TRIGGER_RATE
    return policy.feedback and bool(public_errors)


def stage_plan(policy, recovery, thinking, generated_tokens, remaining):
    """Return parameters and a natural stopping boundary; never force </think>."""
    if policy.fixed_temperature is not None:
        return (dict(temperature=policy.fixed_temperature, top_p=policy.fixed_top_p, top_k=policy.fixed_top_k,
                     presence_penalty=policy.fixed_presence), 'fixed', remaining, False)
    recovering = recovery and (thinking or policy.action_recovery)
    boundary_tokens = policy.length_boundary
    long = thinking and policy.length and generated_tokens >= boundary_tokens
    temperature=(policy.explore_temperature if recovering or long else
                 policy.short_temperature if thinking else policy.action_temperature)
    params = dict(temperature=temperature,
                  top_p=1. if long and not recovering else policy.filtered_top_p,
                  top_k=-1 if long and not recovering else policy.filtered_top_k,
                  presence_penalty=policy.recovery_presence if recovering else policy.baseline_presence)
    boundary = thinking and policy.length and not recovering and generated_tokens < boundary_tokens
    requested = min(remaining, boundary_tokens-generated_tokens) if boundary else remaining
    phase = ('recovery_thought' if thinking and recovering else
             'recovery_action' if recovering else 'long_thought' if long else
             'short_thought' if thinking else 'action')
    return params, phase, requested, thinking
