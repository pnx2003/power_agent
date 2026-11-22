"""Full-support, state-dependent cuts for the original auxiliary-cut MH.

Sampled-token surprisal is a cheap decision-point proxy, NOT next-token entropy.
Every component is normalized over restorable cuts. The caller must use this
same law on the proposed state in the reverse MH correction.
"""

import math


def decision_cut_probabilities(cuts, total_tokens, base_logprobs, boundaries,
                               windows=(2048, 8192, 32768),
                               masses=(.02, .28, .4, .3),
                               surprise_window=8192, boundary_limit=4):
    """Mix uniform, multi-scale recent, action-start, and surprisal-jump cuts."""
    if not cuts:
        return {}
    uniform_mass, recent_mass, boundary_mass, surprise_mass = masses
    uniform = 1 / len(cuts)
    probabilities = {cut: uniform_mass * uniform for cut in cuts}
    recent_sets = [[cut for cut in cuts if cut >= total_tokens - window]
                   for window in windows]
    recent_sets = [positions for positions in recent_sets if positions]
    for positions in recent_sets or [cuts]:
        share = recent_mass / (len(recent_sets) or 1) / len(positions)
        for cut in positions:
            probabilities[cut] += share
    boundaries = [cut for cut in boundaries if cut in probabilities]
    if boundary_limit:
        boundaries = boundaries[-boundary_limit:]
    for cut in boundaries or cuts:
        probabilities[cut] += boundary_mass / len(boundaries or cuts)

    # Clip jumps so one unlikely spelling token cannot monopolize this component.
    # The token AT the cut will be redrawn. Probabilities are recomputed for y,
    # since its token and the global normalizer can differ from those of x.
    jump_weights = {}
    for cut in cuts:
        previous = -base_logprobs[cut - 1] if cut else 0.
        jump_weights[cut] = (min(4., max(0., -base_logprobs[cut] - previous))
                             if cut >= total_tokens - surprise_window else 0.)
    total_jump = math.fsum(jump_weights.values())
    surprise_cuts = {cut for cut in cuts if cut >= total_tokens - surprise_window} or set(cuts)
    for cut in cuts:
        probabilities[cut] += surprise_mass * (
            jump_weights[cut] / total_jump if total_jump else
            (1 / len(surprise_cuts) if cut in surprise_cuts else 0.))
    return probabilities
