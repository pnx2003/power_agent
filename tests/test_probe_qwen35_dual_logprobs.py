import pytest

from scripts import probe_qwen35_dual_logprobs as dual_probe


@pytest.mark.parametrize("base_token_id,valid", [(21, True), (-1, False)])
def test_probe_checks_sampled_token_and_independent_base_score(monkeypatch, base_token_id, valid):
    def fake_post(_opener, _endpoint, path, payload):
        if path == "/tokenize":
            return {"tokens": [11, 12]}
        if payload["sampling_params"]["max_new_tokens"]:
            return {
                "output_ids": [21, 22],
                "meta_info": {
                    "output_token_logprobs": [[-0.1, 21], [-0.2, 22]],
                    "output_token_ids_logprobs": [
                        [[-1.01, base_token_id]], [[-2.01, 22]],
                    ],
                },
            }
        return {"meta_info": {
            "input_token_logprobs": [None, [-1.0, 21], [-2.0, 22]],
        }}

    monkeypatch.setattr(dual_probe, "post", fake_post)
    if valid:
        assert dual_probe.probe("http://example.test")["max_base_rescore_difference"] == pytest.approx(0.01)
    else:
        with pytest.raises(RuntimeError, match="sampled-token base logprobs"):
            dual_probe.probe("http://example.test")
