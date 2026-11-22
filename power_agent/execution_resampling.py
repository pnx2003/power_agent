"""Finite-particle exponential preferences for executed public probes."""
import math


def resampling_probabilities(scores, beta=4.):
    maximum = max(scores)
    weights = [math.exp(beta * (s - maximum)) for s in scores]
    total = sum(weights)
    return [w / total for w in weights]


def sequence_power_probabilities(log_probabilities, alpha=1.01):
    # Independent T=1 proposals: the local q0^alpha/q0 factor is q0^(alpha-1).
    return resampling_probabilities(log_probabilities, beta=alpha - 1.)
