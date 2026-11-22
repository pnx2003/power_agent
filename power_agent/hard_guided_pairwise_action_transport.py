"""Higher pair preference wins; no interpretation of confidence magnitude."""
from power_agent.guided_pairwise_action_transport import GuidedPairwiseActionTransport


class HardGuidedPairwiseActionTransport(GuidedPairwiseActionTransport):
    def version(self):
        return '2026.10.11-research-hard-guided-ordinal1'

    def _sampling_target(self):
        return 'one full-response guided ordinal selection; higher relative preference wins, ties propose; no general scalar posterior claim'

    def _pair_preference_log_ratio(self, probability):
        if self._pair_preference_scale == 0 or probability == .5:
            return 0.
        # The existing log-uniform sampler is bounded below by log(1e-300).
        # Finite sentinels therefore implement exact deterministic decisions
        # in this implementation while keeping JSON records finite.
        return 1e300 if probability > .5 else -1e300

    def _pair_ratio_semantics(self):
        return 'finite numerical sentinel for deterministic ordinal decision, not calibrated log odds'
