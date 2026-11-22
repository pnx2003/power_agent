"""Preserve base sampling on clean API workflows; intervene only on failures."""


def install(gateway):
    from power_agent import progress_sampling_round355 as sampling
    from power_agent import clawarena_progress_round371 as adapter
    from power_agent.skills_guarded_recovery_round445 import install as guarded
    from power_agent.automationbench_adaptation_round442 import fresh_api_error
    from power_agent.skillsbench_feedback_signal_round310 import tool_error
    guarded(sampling)
    adapter.ProgressController = sampling.ProgressController
    adapter.Recipe = sampling.Recipe
    gateway.progress_adapter = adapter.ClawProgress(gateway.JOB['progress_profile'],
        error_detector=lambda messages: fresh_api_error(messages) or bool(tool_error(messages)))
