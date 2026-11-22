"""Frozen, feedback-free thought/action profiles for cross-harness checks."""
from power_agent.progress_sampling_round355 import Recipe


def phase_plan(profile, thinking, remaining):
    recipe=Recipe(**profile)
    if recipe.errors or recipe.loops:
        raise ValueError('Cross-harness phase profiles require feedback-free recipes')
    params=dict(temperature=recipe.thought_temperature if thinking else recipe.action_temperature,
                presence_penalty=recipe.thought_presence if thinking else recipe.action_presence,
                top_p=.95,top_k=20)
    return params, 'phase_thought' if thinking else 'phase_action', remaining, bool(thinking and recipe.always_split)
