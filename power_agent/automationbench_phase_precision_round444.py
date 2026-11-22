"""Separate reasoning from low-temperature API actions at every reply."""
import re


def install(gateway):
    from power_agent import clawarena_progress_round371 as module
    from power_agent.automationbench_adaptation_round442 import fresh_api_error
    from power_agent.skillsbench_feedback_signal_round310 import tool_error
    parent = module.ProgressController
    anchor = gateway.JOB['automation_phase_precision']['thought_temperature']
    action = gateway.JOB['automation_phase_precision'].get('action_temperature', .2)

    class PrecisionController(parent):
        def observe(self, public_error, commands, output, public_delta=None):
            state = super().observe(public_error, commands, output, public_delta)
            if public_error and re.search(r'"(?:code|status_code)"\s*:\s*(?:400|422)\b', output):
                self.active_kind = 'precision'
                self.last['active_error_kind'] = 'precision'
                state = dict(self.last)
            return state

        def parameters(self, thinking):
            params = dict(temperature=anchor if thinking else action,
                          presence_penalty=0., top_p=.95, top_k=20)
            if not self.remaining:
                return params, 'precision444_thought' if thinking else 'precision444_action'
            if self.active_kind == 'precision':
                return dict(params, temperature=min(anchor, .4) if thinking else .1), 'precision444_schema_repair'
            if thinking:
                return dict(params, temperature=min(.8, anchor + .2 * self.pressure),
                            presence_penalty=.1 * self.pressure), 'precision444_recovery_thought'
            return params, 'precision444_recovery_action'

    module.ProgressController = PrecisionController
    gateway.progress_adapter = module.ClawProgress(gateway.JOB['progress_profile'],
        error_detector=lambda messages: fresh_api_error(messages) or bool(tool_error(messages)))
