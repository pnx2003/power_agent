"""Decode accounting for an incumbent and all of its discarded proposals.

The denominator is actual incumbent generation, not final retained tokens or
the unknown cost of a counterfactual IID baseline. Prefill and tools are separate.
"""

from dataclasses import dataclass
import math


@dataclass
class DecodeLedger:
    proposal_multiplier: float | None = None
    incumbent_tokens: int = 0
    proposal_tokens: int = 0
    proposal_token_limit: int | None = None

    def __post_init__(self):
        if self.proposal_multiplier is not None and (
                not math.isfinite(self.proposal_multiplier)
                or self.proposal_multiplier < 0):
            raise ValueError('proposal token multiplier must be finite and nonnegative')
        if self.proposal_token_limit is not None and self.proposal_token_limit < 0:
            raise ValueError('proposal token limit must be nonnegative')

    def charge(self, new_tokens, retain):
        if retain:
            self.incumbent_tokens += new_tokens
        else:
            self.proposal_tokens += new_tokens

    def remaining(self):
        limits = []
        if self.proposal_multiplier is not None:
            limits.append(math.floor(self.proposal_multiplier * self.incumbent_tokens))
        if self.proposal_token_limit is not None:
            limits.append(self.proposal_token_limit)
        return max(0, min(limits) - self.proposal_tokens) if limits else None

    def allows(self, maximum_new_tokens):
        remaining = self.remaining()
        return remaining is None or maximum_new_tokens <= remaining

    def summary(self):
        return dict(incumbent_generated_tokens=self.incumbent_tokens,
                    proposal_generated_tokens=self.proposal_tokens,
                    proposal_token_multiplier=self.proposal_multiplier,
                    proposal_token_limit=self.proposal_token_limit,
                    proposal_token_credit=self.remaining(),
                    cost_denominator='actual_incumbent_decode_not_iid_baseline',
                    excluded_costs=['prefill', 'base_rescore', 'tools', 'snapshots'])
