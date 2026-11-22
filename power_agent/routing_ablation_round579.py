"""Sharing and error-routing removals of the published reference controller."""
class SharedPhaseAdapter:
    def __init__(self, base):
        self.base = base

    def plan(self, messages):
        result = self.base.plan(messages)
        thought = dict(result['thought_parameters'])
        result.update(action_parameters=thought, split=False, routing_ablation579='shared_phase_parameters')
        return result
