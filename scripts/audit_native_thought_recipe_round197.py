"""Native-stage densities require no truncated-top64 normalization."""
from power_agent.native_thought_recipe_round197 import native_thought_profiles
from scripts.audit_phase_recipe_round188 import audit_phase_reply


def audit_native_thought_reply(wire, published, *, action_code=True, **kwargs):
    return audit_phase_reply(wire, published, action_code=action_code,
        phase_parameters=native_thought_profiles(action_code), **kwargs)
