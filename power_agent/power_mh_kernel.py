"""Auxiliary-cut MH probabilities (all scores are natural logarithms)."""

import math


def repetitive_token_tail(tokens, tail_tokens=256):
    """Detect a periodic unfinished suffix, rather than repeated words anywhere."""
    if tail_tokens <= 0 or len(tokens) < tail_tokens:
        return False
    tail = tokens[-tail_tokens:]
    return any(all(token == tail[i % period] for i, token in enumerate(tail))
               for period in range(1, 33) if tail_tokens >= 8 * period)


def boundary_mixture_probability(cut, token_probability, boundaries, probability):
    if not boundaries:
        return token_probability
    return ((1 - probability) * token_probability
            + (probability / len(boundaries) if cut in boundaries else 0.0))


def global_cut_probability(total_tokens, window, probability, scale_by_length=False):
    """Keep the expected global regeneration cost bounded by the window.

    This changes the auxiliary proposal, not the power target. Both directions
    must evaluate this function at their own trajectory length.
    """
    if scale_by_length and window:
        return probability * min(1.0, window / max(1, total_tokens))
    return probability


def cut_probability(cut, cuts, total_tokens, window=0, global_probability=1.0,
                    scale_by_length=False):
    if cut not in cuts:
        return 0.0
    if not window:
        return 1.0 / len(cuts)
    recent = [i for i in cuts if i >= total_tokens - window]
    if not recent:
        return 1.0 / len(cuts)
    global_probability = global_cut_probability(
        total_tokens, window, global_probability, scale_by_length)
    return (global_probability / len(cuts)
            + ((1.0 - global_probability) / len(recent) if cut in recent else 0.0))


def log_mh_ratio(alpha, current_base, proposed_base, current_q, proposed_q,
                 forward_cut_probability, reverse_cut_probability):
    if reverse_cut_probability == 0:
        return -math.inf
    return (alpha * (proposed_base - current_base) + current_q - proposed_q
            + math.log(reverse_cut_probability) - math.log(forward_cut_probability))
