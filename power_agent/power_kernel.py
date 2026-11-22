"""Suffix proposal probabilities and a declared, length-normalized tilt."""

import math


def cut_probabilities(cuts, recent_probability=0.9, recent_limit=4):
    """A mixture of uniform full-history and uniform recent-boundary cuts."""
    if not 0 <= recent_probability < 1 or recent_limit < 1:
        raise ValueError('cut mixture must leave nonzero full-history support')
    if not cuts:
        return {}
    recent = set(cuts[-recent_limit:])
    return {cut: (1 - recent_probability) / len(cuts)
            + (recent_probability / len(recent) if cut in recent else 0)
            for cut in cuts}


def token_mass_cut_probabilities(turns, cuts):
    """Map uniform policy-token cuts onto the preceding restorable boundary.

    An interactive Agent can restore the environment only before a complete
    action turn.  Each available boundary therefore represents the policy
    tokens up to the next available boundary.  Weighting by that token mass
    is the executable analogue of choosing a generated-token position
    uniformly.  Observation/tool-result tokens are intentionally absent.
    """
    if not cuts:
        return {}
    ordered = sorted(cuts)
    if ordered[0] < 0 or ordered[-1] >= len(turns):
        raise ValueError('cuts must index non-empty turn suffixes')
    if len(set(ordered)) != len(ordered):
        raise ValueError('cuts must be unique')
    masses = {}
    for position, cut in enumerate(ordered):
        end = ordered[position + 1] if position + 1 < len(ordered) else len(turns)
        masses[cut] = sum(
            len(turn.response.completion_token_ids or []) for turn in turns[cut:end]
        )
        if masses[cut] <= 0:
            raise ValueError('each restorable interval must contain policy tokens')
    total = sum(masses.values())
    return {cut: mass / total for cut, mass in masses.items()}


def cut_log_correction(cut, current, proposed):
    """Reverse minus forward probability of selecting this same boundary."""
    if proposed.get(cut, 0) == 0:
        return -math.inf
    return math.log(proposed[cut]) - math.log(current[cut])


def turn_tilt_weight(turns, alpha):
    """log(target / proposal) for p(tau) exp((alpha-1) sum mean(log p)).

    The full log p - log q term is essential when proposal temperature differs
    from one. At q=p it cancels, avoiding a raw sequence-length penalty while
    retaining a precise target instead of normalizing the MH correction.
    """
    return math.fsum(
        math.fsum(turn.base_logprobs) - math.fsum(turn.proposal_logprobs)
        + (alpha - 1) * math.fsum(turn.base_logprobs) / len(turn.base_logprobs)
        for turn in turns
    )
