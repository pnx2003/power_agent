"""Enumerate a tiny interactive token tree; optionally check remote logprobs.

EOS gives variable-length states. A changes the next observation and hence the
next-token law. BB is a deterministic invalid-generation constraint. This tests
stationarity of a fixed-horizon kernel, NOT convergence of a growing-horizon run.
"""

import argparse
import json
import math
from pathlib import Path
import sys
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from power_agent.power_mh_kernel import cut_probability, log_mh_ratio, boundary_mixture_probability


def distribution(prefix):
    if not prefix:
        return {'A': .5, 'B': .35, 'E': .15}
    if prefix[-1] == 'A':
        return {'A': .15, 'B': .25, 'E': .6}
    return {'A': .55, 'B': .4, 'E': .05}


def tree(prefix=(), horizon=3):
    if len(prefix) == horizon or (prefix and prefix[-1] == 'E'):
        return [prefix]
    return [leaf for token in distribution(prefix) for leaf in tree(prefix + (token,), horizon)]


def score(state, alpha=2, proposal_temperature=None):
    base = proposal = 0.0
    beta = alpha if proposal_temperature is None else 1.0 / proposal_temperature
    for i, token in enumerate(state):
        probabilities = distribution(state[:i])
        base += math.log(probabilities[token])
        proposal += beta * math.log(probabilities[token]) - math.log(
            sum(p ** beta for p in probabilities.values()))
    return base, proposal


def matrix_report(window=0, global_probability=1., retry_invalid=False, busy_skip=False,
                  scale_by_length=False, boundary_probability=0, proposal_temperature=None):
    def state_score(state):
        return score(state, proposal_temperature=proposal_temperature)
    leaves = tree()
    valid = [s for s in leaves if s[:2] != ('B', 'B')]
    masses = [math.exp(2 * state_score(s)[0]) for s in valid]
    target = [p / sum(masses) for p in masses]
    matrix = [[0.0] * len(valid) for _ in valid]
    for i, current in enumerate(valid):
        cuts = list(range(len(current)))
        valid_proposal_mass = 0.0
        for cut in cuts:
            forward = cut_probability(cut, cuts, len(current), window, global_probability,
                                      scale_by_length)
            forward = boundary_mixture_probability(
                cut, forward, list(range(0, len(current), 2))[-2:], boundary_probability)
            prefix_q = state_score(current[:cut])[1]
            for j, candidate in enumerate(valid):
                if len(candidate) <= cut or candidate[:cut] != current[:cut]:
                    continue
                cb, cq = state_score(current)
                pb, pq = state_score(candidate)
                q = forward * math.exp(pq - prefix_q)
                valid_proposal_mass += q
                reverse = cut_probability(cut, list(range(len(candidate))), len(candidate),
                                          window, global_probability, scale_by_length)
                reverse = boundary_mixture_probability(
                    cut, reverse, list(range(0, len(candidate), 2))[-2:], boundary_probability)
                ratio = log_mh_ratio(2, cb, pb, cq, pq, forward, reverse)
                if i != j:
                    matrix[i][j] += q * math.exp(min(0., ratio))
        if retry_invalid:
            matrix[i] = [p / valid_proposal_mass for p in matrix[i]]
        if busy_skip and current[0] == 'B':
            matrix[i] = [0.0] * len(valid)
        matrix[i][i] = 1. - sum(matrix[i])
    next_target = [sum(target[i] * matrix[i][j] for i in range(len(valid)))
                   for j in range(len(valid))]
    balance = max(abs(target[i] * matrix[i][j] - target[j] * matrix[j][i])
                  for i in range(len(valid)) for j in range(len(valid)))
    initial = [math.exp(state_score(s)[1]) for s in valid]
    initial = [p / sum(initial) for p in initial]
    for _ in range(4):
        initial = [sum(initial[i] * matrix[i][j] for i in range(len(valid)))
                   for j in range(len(valid))]
    return dict(states=len(valid), detailed_balance_max_error=balance,
                stationarity_tv=.5 * sum(abs(a-b) for a,b in zip(target, next_target)),
                after_four_updates_tv=.5 * sum(abs(a-b) for a,b in zip(target, initial)))


def remote_probe(endpoint):
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file('/cpfs01/pnx/models/Qwen/Qwen3.6-35B-A3B/tokenizer.json')
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    prefix = tokenizer.encode('<|im_start|>user\nWhat is 17 + 28?\n<|im_end|>\n'
                              '<|im_start|>assistant\n<think>\n', add_special_tokens=False).ids
    def request(temperature, ids=prefix):
        payload = dict(input_ids=ids, sampling_params=dict(max_new_tokens=1,
            temperature=temperature, top_p=1., top_k=-1, sampling_seed=20260926),
            return_logprob=True, return_text_in_logprobs=False, top_logprobs_num=20,
            logprob_start_len=len(ids)-1)
        req = urllib.request.Request(endpoint.rstrip('/') + '/generate',
            data=json.dumps(payload).encode(), headers={'Content-Type':'application/json'})
        with opener.open(req, timeout=120) as response:
            return json.load(response)
    measurements = []
    for _ in range(3):
        base = request(1., prefix)
        tempered = request(.5, prefix)
        p = {row[1]: row[0] for row in base['meta_info']['output_top_logprobs'][0]}
        q = {row[1]: row[0] for row in tempered['meta_info']['output_top_logprobs'][0]}
        common = p.keys() & q.keys()
        differences = [q[k] - 2*p[k] for k in common]
        measurements.append(dict(common_tokens=len(common),
            q_minus_alpha_p_spread=max(differences)-min(differences)))
        prefix += tempered['output_ids']
    return dict(endpoint=endpoint, measurements=measurements,
                passed=all(m['common_tokens'] >= 5 and m['q_minus_alpha_p_spread'] < .1
                           for m in measurements))


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument('--endpoint')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = {
        'uniform_valid_rejections': matrix_report(),
        'mixture_valid_rejections': matrix_report(1, .125),
        'retry_until_valid_without_correction': matrix_report(retry_invalid=True),
        'state_dependent_busy_skip': matrix_report(busy_skip=True),
    }
    if args.endpoint:
        result['remote_logprobs'] = remote_probe(args.endpoint)
    output = json.dumps(result, indent=2) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output)
    print(output)


if __name__ == '__main__':
    run()
