"""Verify sampled-token proposal and base logprobs from an SGLang server."""

from __future__ import annotations

import argparse
import json
import math
import urllib.request


def post(opener, endpoint: str, path: str, payload: dict) -> dict:
    request = urllib.request.Request(
        endpoint + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with opener.open(request, timeout=120) as response:
        return json.load(response)


def probe(endpoint: str, max_rescore_difference: float | None = 0.1) -> dict:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    prompt = (
        "<|im_start|>user\nWhat is 17 + 28?\n<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    prefix = post(opener, endpoint, "/tokenize", {"prompt": prompt})["tokens"]
    generated = post(opener, endpoint, "/generate", {
        "input_ids": prefix,
        "sampling_params": {
            "max_new_tokens": 16, "temperature": 0.5,
            "top_p": 1.0, "top_k": -1, "sampling_seed": 20260927,
        },
        "return_logprob": True,
        "return_text_in_logprobs": False,
        "logprob_start_len": len(prefix) - 1,
        "token_ids_logprob": [-1],
    })
    ids = generated["output_ids"]
    meta = generated["meta_info"]
    proposal = meta.get("output_token_logprobs") or []
    base_rows = meta.get("output_token_ids_logprobs") or []
    if not ids or len(ids) != len(proposal) or len(ids) != len(base_rows):
        raise RuntimeError("missing or misaligned dual logprob rows")
    base = []
    for token_id, q_row, p_row in zip(ids, proposal, base_rows, strict=True):
        if (q_row[1] != token_id or len(p_row) != 1
                or p_row[0][1] != token_id):
            raise RuntimeError(
                "server does not return sampled-token base logprobs; "
                "the dual-logprob sampler patch is missing or incompatible"
            )
        base.append(float(p_row[0][0]))

    scored = post(opener, endpoint, "/generate", {
        "input_ids": prefix + ids,
        "sampling_params": {"max_new_tokens": 0, "temperature": 1.0},
        "return_logprob": True,
        "return_text_in_logprobs": False,
        "logprob_start_len": len(prefix) - 1,
    })
    rows = (scored["meta_info"].get("input_token_logprobs") or [])[1:]
    if len(rows) != len(ids) or any(row[1] != token_id for row, token_id in zip(rows, ids)):
        raise RuntimeError("independent T=1 rescore is misaligned")
    differences = [abs(value - float(row[0])) for value, row in zip(base, rows)]
    if (not all(math.isfinite(value) for value in differences)
            or (max_rescore_difference is not None
                and max(differences) >= max_rescore_difference)):
        raise RuntimeError(f"dual/base rescore disagreement: {max(differences):.6f}")
    return {
        "dual_logprob_ok": True,
        "generated_tokens": len(ids),
        "max_base_rescore_difference": max(differences),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="http://127.0.0.1:18600")
    parser.add_argument("--max-rescore-difference", type=float, default=0.1)
    args = parser.parse_args()
    print(json.dumps(probe(args.endpoint.rstrip("/"), args.max_rescore_difference), indent=2))
