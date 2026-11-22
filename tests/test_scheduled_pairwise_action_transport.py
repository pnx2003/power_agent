from types import SimpleNamespace
from unittest.mock import patch

from power_agent.pairwise_action_transport import PairwiseActionTransport
from power_agent.scheduled_pairwise_action_transport import ScheduledPairwiseActionTransport


def test_pre_response_gate_preserves_enabled_pair_scorer_resources():
    actor = object.__new__(ScheduledPairwiseActionTransport)
    actor._mh_min_observed_turns = 3
    events = []
    actor._event = lambda name, **kw: events.append((name, kw))
    def prepare(self, state, model, pending):
        self._action_domain_limit = 8192
        self._action_frozen_resources = dict(proposal_reply_cap=8192, seconds_left=100.)
    with patch.object(PairwiseActionTransport, '_prepare_action_generation', prepare):
        actor._prepare_action_generation(SimpleNamespace(turns=[1,2]), None, False)
        assert actor._action_domain_limit == 0
        assert actor._action_frozen_resources['proposal_reply_cap'] == 0
        assert not events[-1][1]['enabled']
        actor._prepare_action_generation(SimpleNamespace(turns=[1,2,3]), None, False)
        assert actor._action_domain_limit == 8192
        assert actor._action_frozen_resources == dict(proposal_reply_cap=8192, seconds_left=100.)
        assert events[-1][1]['schedule_frozen_before_response']
