"""Distribution-level experience tilt; no gradient updates or Agent reranking.

Return estimates and state/action neighborhoods must be supplied by an offline
critic/retriever. This module does not infer success from a completion marker.
"""

from dataclasses import dataclass
import math

from power_agent.power_mh_kernel import log_mh_ratio


def logsumexp(values):
    maximum = max(values)
    return maximum+math.log(math.fsum(math.exp(v-maximum) for v in values))


def tilted_logprobs(log_prior, scores, beta):
    """Exact solution of E_Q[score] - KL(Q||prior)/beta on supplied support.

This is over the supplied discrete support, not an inferred all-token policy.
The caller chooses whether the prior is the base or normalized power prior.
"""
    if len(log_prior) != len(scores) or not log_prior or beta < 0:
        raise ValueError('nonempty matching arrays and beta >=0 required')
    logits = [p+beta*a for p, a in zip(log_prior, scores)]
    normalizer = logsumexp(logits)
    return [value-normalizer for value in logits]


@dataclass(frozen=True)
class ExperienceNeighbor:
    action: str
    estimated_return: float
    weight: float = 1.


def memory_advantages(neighbors, actions, prior_count=2.):
    """State-local weighted returns, with unknown actions neutral.

Weights express state relevance and label confidence. All-positive identical
returns yield zero advantages, rather than rewarding every seen action.
Return values are estimates of the teacher/critic, not proven base-policy Q.
"""
    if prior_count < 0:
        raise ValueError('prior_count must be nonnegative')
    neighbors = [n for n in neighbors if n.weight > 0]
    mass = math.fsum(n.weight for n in neighbors)
    if not mass:
        return dict(baseline=None, advantages={a: 0. for a in actions})
    baseline = math.fsum(n.weight*n.estimated_return for n in neighbors)/mass
    advantages = {}
    for action in actions:
        matched = [n for n in neighbors if n.action == action]
        action_mass = math.fsum(n.weight for n in matched)
        advantages[action] = (math.fsum(n.weight*(n.estimated_return-baseline) for n in matched)
                              /(action_mass+prior_count) if action_mass else 0.)
    return dict(baseline=baseline, advantages=advantages)


def bounded_decision_score(advantages, gamma=.95, bound=1.):
    """Explicit bounded proxy: normalized discounted decision advantages.

Counts executed decisions once, not each token. This choice is not the RL
discounted total return. A diagnostic step may have positive long-term value.
"""
    if not 0 <= gamma <= 1 or bound <= 0:
        raise ValueError('gamma in [0,1] and positive bound required')
    if not advantages:
        return 0.
    weights = [gamma**i for i in range(len(advantages))]
    return math.fsum(w*max(-bound, min(bound, a)) for w, a in zip(weights, advantages))/math.fsum(weights)


def experience_log_mh_ratio(alpha, beta, current_base, proposed_base,
                            current_q, proposed_q, forward_cut_probability,
                            reverse_cut_probability, current_score, proposed_score):
    """MH for p(trajectory)^alpha * exp(beta*fixed_memory_score).

Keep actual proposal probabilities, including any memory-induced changes.
Memory and scoring rules must be frozen or included in the Markov state.
"""
    ratio = log_mh_ratio(alpha, current_base, proposed_base, current_q, proposed_q,
                         forward_cut_probability, reverse_cut_probability)
    return ratio+beta*(proposed_score-current_score)


def memory_density_ratio_log_target(base_logprob, memory_logprob, alpha, beta):
    """Label-free alternative: p_base^alpha * (p_memory/p_base)^beta.

The likelihood ratio is an imitation proxy, not a true advantage estimate.
For alpha>=1 and 0<=beta<=alpha, Holder gives finite total mass even on a
countable sequence space. At beta=alpha this is memory-conditioned power.
Both scores must concern the same sequence and independently fixed contexts.
"""
    if alpha < 1 or not 0 <= beta <= alpha:
        raise ValueError('alpha>=1 and beta in [0,alpha] required')
    if beta == 0:
        return alpha*base_logprob
    if beta == alpha:
        return alpha*memory_logprob
    return (alpha-beta)*base_logprob+beta*memory_logprob


def tilt_kl_bound(beta, score_range):
    """KL(tilted || prior) <= min(beta*range, beta^2*range^2/8).

For bounded scores; follows from K'(beta)=beta*Var_beta(score). This budget
is relative to the specified prior, which may already be a power prior.
"""
    if beta < 0 or score_range < 0:
        raise ValueError('nonnegative beta and score range required')
    return min(beta*score_range, beta*beta*score_range*score_range/8.)
