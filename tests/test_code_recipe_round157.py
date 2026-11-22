import asyncio
import math
import random
from types import SimpleNamespace

import pytest

from power_agent.code_recipe_sampling_round157 import CodeRecipeLLM, retained_mass


def test_joint_filter_matches_installed_kernel_strict_greater_rule():
    rng = random.Random(157)
    # Include ordinary distributions and ties crossing both filter boundaries.
    distributions = [[.5, .2, .2, .1], [.4, .2, .2, .1, .1]]
    for _ in range(40):
        values = [rng.random() ** 4 for _ in range(100)]
        total = sum(values)
        distributions.append(sorted([v / total for v in values], reverse=True))
    for probabilities in distributions:
        entries = [[math.log(p), i, None] for i, p in enumerate(probabilities)]
        for k, threshold in [(1, .95), (2, .6), (20, .95)]:
            accepted = [p for p in probabilities if
                        sum(q > p for q in probabilities) < k and
                        math.fsum(q for q in probabilities if q > p) < threshold]
            # Supply an extra below-boundary value when all real values qualify.
            telemetry = entries + [[-1000., 999, None]]
            mass, count = retained_mass(telemetry, threshold, k)
            assert mass == pytest.approx(math.fsum(accepted))
            assert count == len(accepted)


def test_recipe_uses_one_request_and_normalizes_actual_sampled_density():
    model = object.__new__(CodeRecipeLLM)
    model.enable_code_recipe = True
    model.returned_budget = SimpleNamespace(allowance=lambda n: n, charge=lambda n: charges.append(n))
    model.stop_token_ids = [99]
    model.recipe_records = []
    model.recipe_emit = lambda r: None
    charges, requests = [], []
    top = [[math.log(p), i, None] for i, p in enumerate([.6, .3, .06, .04])]
    async def generate(payload):
        requests.append(payload)
        assert payload['sampling_params']['sampling_seed'] is None
        assert payload['sampling_params']['temperature'] == .6
        assert payload['sampling_params']['top_k'] == 20
        return dict(meta_info=dict(output_token_logprobs=[[math.log(.3), 1, None]],
                                  output_top_logprobs=[top], finish_reason=dict(type='length')))
    model._post_generate = generate
    result = asyncio.run(model._generate_suffix_at_temperature(
        [100, 101], 80000, SimpleNamespace(add_meta=lambda *a, **k: None), .6))
    assert result[0] == [1]
    assert result[1] == pytest.approx([math.log(.3 / .96)])
    assert result[2] == result[1]
    assert charges == [1] and len(requests) == 1
