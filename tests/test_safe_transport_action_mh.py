import asyncio
from types import SimpleNamespace

import pytest

from power_agent.experience_sampling_ablation import SamplingComputeLLM
from power_agent.safe_transport_action_mh import InputLogprobLLM, SafeActionBoundaryValueMH, SafeBaseReferenceActionMH
from research.sampling.power_sampling import _Usage


def test_density_uses_input_scores_and_charges_auxiliary_token(monkeypatch):
    payloads = []
    async def post(self, payload):
        payloads.append(payload)
        return dict(output_ids=[99], meta_info=dict(prompt_tokens=4, completion_tokens=1,
            input_token_logprobs=[[None,102],[-.2,21],[-.3,22]],
            output_token_logprobs=[[-5.,99]]))
    monkeypatch.setattr(SamplingComputeLLM, '_post_generate', post)
    llm = object.__new__(InputLogprobLLM)
    llm.cut_strategy = 'uniform'
    usage = _Usage()
    scores, _ = asyncio.run(llm._score_under_base([101,102], [21,22], usage))
    assert scores == [-.2,-.3]
    assert usage.completion_tokens == 1
    assert payloads[0]['sampling_params']['max_new_tokens'] == 1
    assert 'token_ids_logprob' not in payloads[0]


def test_requested_token_scores_fail_before_network(monkeypatch):
    async def post(*args):
        pytest.fail('Forbidden scoring request reached the server')
    monkeypatch.setattr(SamplingComputeLLM, '_post_generate', post)
    llm = object.__new__(InputLogprobLLM)
    with pytest.raises(ValueError, match='forbids requested-token'):
        asyncio.run(llm._post_generate(dict(token_ids_logprob=[1,2],
            sampling_params=dict(max_new_tokens=1))))


@pytest.mark.parametrize('cls,overhead', [(SafeActionBoundaryValueMH,4),(SafeBaseReferenceActionMH,6)])
def test_actor_initialization_selects_compatible_critic(tmp_path, cls, overhead):
    import json
    from pathlib import Path
    cfg = json.loads(Path('/cpfs01/pnx/power_agent/artifacts/research-v2-boundary_value-query-optimize-remote145-20261011.json').read_text())
    spec = cfg['agents'][0]
    actor = cls(logs_dir=tmp_path, model_name=spec['model_name'], **spec['kwargs'])
    assert actor._public_value_score_backend == 'prefill_choices'
    assert actor._action_overhead_tokens == overhead
    assert isinstance(actor._llm, InputLogprobLLM)
