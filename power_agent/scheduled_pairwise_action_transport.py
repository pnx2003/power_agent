"""Ordinal transport only after a fixed number of observed interactions."""
from power_agent.pairwise_action_transport import PairwiseActionTransport


class ScheduledPairwiseActionTransport(PairwiseActionTransport):
    def __init__(self, *args, mh_min_observed_turns=3, **kwargs):
        self._mh_min_observed_turns = int(mh_min_observed_turns)
        if self._mh_min_observed_turns < 0:
            raise ValueError('minimum observed turns must be nonnegative')
        super().__init__(*args, **kwargs)

    def version(self):
        return '2026.10.11-research-scheduled-pairwise-transport1'

    def _prepare_action_generation(self, state, model, pending):
        super()._prepare_action_generation(state, model, pending)
        enabled = len(state.turns) >= self._mh_min_observed_turns
        if not enabled:
            self._action_domain_limit = 0
            self._action_frozen_resources['proposal_reply_cap'] = 0
        self._event('pair_transport_schedule_frozen', observed_turns=len(state.turns),
            minimum_observed_turns=self._mh_min_observed_turns, enabled=enabled,
            maximum_eligible_response_tokens=self._action_domain_limit,
            schedule_frozen_before_response=True)
