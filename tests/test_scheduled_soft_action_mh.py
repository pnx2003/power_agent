from types import SimpleNamespace
from unittest.mock import patch

from power_agent.context_delayed_action_mh import ContextDelayedActionMH
from power_agent.scheduled_soft_action_mh import ScheduledSoftActionMH


def test_schedule_uses_prior_observations_and_changes_frozen_support():
    actor = object.__new__(ScheduledSoftActionMH)
    actor._mh_min_observed_turns = 3
    events = []
    actor._event = lambda name, **details: events.append((name, details))

    def parent_prepare(self, state, model, pending):
        self._action_domain_limit = 8192
        self._action_frozen_resources = {'proposal_reply_cap': 8192}

    with patch.object(ContextDelayedActionMH, '_prepare_action_generation', parent_prepare):
        actor._prepare_action_generation(SimpleNamespace(turns=[1, 2]), None, False)
        assert actor._action_domain_limit == 0
        assert actor._action_frozen_resources['proposal_reply_cap'] == 0
        assert not events[-1][1]['enabled']
        actor._prepare_action_generation(SimpleNamespace(turns=[1, 2, 3]), None, False)
        assert actor._action_domain_limit == 8192
        assert actor._action_frozen_resources['proposal_reply_cap'] == 8192
        assert events[-1][1]['enabled']


def test_zero_delay_keeps_early_kernel_enabled():
    actor = object.__new__(ScheduledSoftActionMH)
    actor._mh_min_observed_turns = 0
    actor._event = lambda *args, **kwargs: None

    def parent_prepare(self, state, model, pending):
        self._action_domain_limit = 123
        self._action_frozen_resources = {'proposal_reply_cap': 123}

    with patch.object(ContextDelayedActionMH, '_prepare_action_generation', parent_prepare):
        actor._prepare_action_generation(SimpleNamespace(turns=[]), None, False)
    assert actor._action_domain_limit == 123
