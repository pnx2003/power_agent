"""Full-support token cuts with bounded expected history rewind cost."""

import re

from power_agent.decision_cut_kernel import decision_cut_probabilities


_FAILURE_HINT = re.compile(r'Traceback \(most recent call last\):|\bfatal error:|\berror:|\bAssertionError\b|\bFAILED\b')


def public_failure_hint(output):
    """Heuristic over an already observed tool output, not a verifier or reward."""
    return bool(_FAILURE_HINT.search(output or ''))


def cost_aware_cut_probabilities(cuts, total_tokens, base_logprobs,
                                 execution_boundaries, write_boundaries,
                                 failure_boundaries=(), local_window=2048,
                                 execution_scale=4096, write_scale=8192,
                                 failure_scale=8192):
    """Mix token and structural proposals, preserving all restorable support.

    Nominal masses: global .02, local .33, surprisal .20, execution .10,
    writes .25, public failures .10. The global component scales by W/T.
    Each historical boundary keeps its original 1/n mass, thinned by
    min(1, scale / suffix_length)**2. Unspent mass moves to local tokens.
    Normalizing the thinned boundaries back to their nominal mass would undo
    the cost bound when the only write is far in the past. MH must evaluate
    this law separately on the proposed state for the reverse-cut term.
    """
    if not cuts:
        return {}
    global_mass = .02 * min(1., local_window / max(1, total_tokens))
    law = decision_cut_probabilities(
        cuts, total_tokens, base_logprobs, [], windows=(local_window,),
        masses=(global_mass, .33 + .02 - global_mass, 0., .20),
        surprise_window=local_window, boundary_limit=0)
    local = [c for c in cuts if c >= total_tokens-local_window] or cuts
    execution = set(execution_boundaries).intersection(law)
    components = ((execution, .10, execution_scale),
                  (set(write_boundaries).intersection(execution), .25, write_scale),
                  (set(failure_boundaries).intersection(execution), .10, failure_scale))
    for boundaries, mass, scale in components:
        spent = 0.
        for cut in boundaries:
            share = mass / len(boundaries) * min(1., scale/max(1, total_tokens-cut))**2
            law[cut] += share
            spent += share
        remainder = (mass-spent) / len(local)
        for cut in local:
            law[cut] += remainder
    return law
