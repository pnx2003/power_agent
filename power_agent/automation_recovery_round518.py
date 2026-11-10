"""Keep the original sampler; widen recovery support only after public feedback."""
from power_agent.automationbench_feedback_round468 import Adapter as Original


class Adapter(Original):
    def plan(self, messages):
        plan = super().plan(messages)
        config = self.config
        state = plan['state']
        if (config.get('recovery_support') and state.get('active')
                and state.get('active_error_kind') != 'precision'):
            # Temperature cannot recover tokens excluded by top-k/top-p.
            plan['thought_parameters'].update(top_p=1., top_k=-1)
            plan['thought_stage'] = 'automation_recovery_support518'
        if config.get('thought_guard'):
            plan['thought_guard'] = dict(config['thought_guard'])
        plan['split'] = plan['thought_parameters'] != plan['action_parameters']
        return plan
