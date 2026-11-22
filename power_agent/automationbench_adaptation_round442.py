"""Cool-anchor feedback sampling using only public API results."""
import json
import re


def api_error(content):
    if isinstance(content, str):
        try:
            content = json.loads(content)
        except ValueError:
            return False
    if isinstance(content, list):
        return any(api_error(part.get('text', '')) for part in content if isinstance(part, dict))
    if not isinstance(content, dict):
        return False
    return bool(content.get('error') or content.get('is_error') is True
                or content.get('success') is False
                or isinstance(content.get('status_code'), int) and content['status_code'] >= 400)


def fresh_api_error(messages):
    last = max((i for i, m in enumerate(messages) if m.get('role') == 'assistant'), default=-1)
    return any(api_error(m.get('content', '')) or m.get('is_error') is True
               for m in messages[last + 1:] if m.get('role') == 'tool')


def install(gateway):
    from power_agent import clawarena_progress_round371 as adapter_module
    from power_agent.skillsbench_feedback_signal_round310 import tool_error
    original_controller = adapter_module.ProgressController

    class AutomationController(original_controller):
        def observe(self, public_error, commands, output, public_delta=None):
            state = super().observe(public_error, commands, output, public_delta)
            if public_error and re.search(r'"(?:code|status_code)"\s*:\s*(?:400|422)\b', output):
                self.active_kind = 'precision'
                self.last['active_error_kind'] = 'precision'
                state = dict(self.last)
            return state

        def parameters(self, thinking):
            params = dict(temperature=.6, presence_penalty=0., top_p=.95, top_k=20)
            if not self.remaining:
                return params, 'automation_anchor442'
            if not thinking:
                if self.active_kind == 'precision':
                    return dict(params, temperature=.4), 'automation_precision_action442'
                return params, 'automation_anchor_action442'
            if self.active_kind == 'precision':
                return params, 'automation_precision_thought442'
            return dict(params, temperature=.6 + .2 * self.pressure,
                        presence_penalty=.2 * self.pressure), 'automation_mild_recovery442'

    adapter_module.ProgressController = AutomationController
    gateway.progress_adapter = adapter_module.ClawProgress(gateway.JOB['progress_profile'],
        error_detector=lambda messages: fresh_api_error(messages) or bool(tool_error(messages)))
