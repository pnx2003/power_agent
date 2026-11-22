"""Original-reference soft policy improvement with a pre-response schedule."""
from power_agent.context_delayed_action_mh import ContextDelayedActionMH


class ScheduledSoftActionMH(ContextDelayedActionMH):
    def __init__(self, *args, mh_min_observed_turns=0, **kwargs):
        self._mh_min_observed_turns = int(mh_min_observed_turns)
        if self._mh_min_observed_turns < 0:
            raise ValueError('minimum observed turns must be nonnegative')
        kwargs.setdefault('reference_value_tilt', 'exponential_mean')
        super().__init__(*args, **kwargs)

    def version(self):
        return '2026.10.11-research-scheduled-soft-action-mh1'

    def _prepare_action_generation(self, state, model, pending):
        super()._prepare_action_generation(state, model, pending)
        enabled = len(state.turns) >= self._mh_min_observed_turns
        if not enabled:
            self._action_domain_limit = 0
            self._action_frozen_resources['proposal_reply_cap'] = 0
        self._action_frozen_resources['mh_min_observed_turns'] = self._mh_min_observed_turns
        self._event('soft_mh_schedule_frozen',
                    observed_turns=len(state.turns),
                    minimum_observed_turns=self._mh_min_observed_turns,
                    enabled=enabled, maximum_eligible_response_tokens=self._action_domain_limit,
                    schedule_frozen_before_response=True)
