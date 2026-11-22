"""Check the local serving contract before spending a benchmark rollout budget."""

import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
import urllib.error
import urllib.request

from tokenizers import Tokenizer


def probe(wait_seconds, endpoint='http://127.0.0.1:8000'):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    endpoint = endpoint.rstrip('/')
    deadline = time.monotonic() + wait_seconds
    while True:
        try:
            with opener.open(endpoint + '/v1/models', timeout=3) as response:
                models = json.load(response)
            break
        except (urllib.error.URLError, TimeoutError):
            if time.monotonic() >= deadline:
                raise
            time.sleep(min(10, max(0, deadline - time.monotonic())))
    assert any(m['id'] == 'Qwen/Qwen3.6-35B-A3B' for m in models['data'])
    tokenizer = Tokenizer.from_file('/cpfs01/pnx/models/Qwen/Qwen3.6-35B-A3B/tokenizer.json')
    prefix = tokenizer.encode(
        '<|im_start|>user\nWhat is 17 + 28?\n<|im_end|>\n<|im_start|>assistant\n<think>\n',
        add_special_tokens=False).ids

    def generate(payload):
        request = urllib.request.Request(endpoint + '/generate',
            data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
        with opener.open(request, timeout=120) as response:
            return json.load(response)

    data = generate(dict(input_ids=prefix,
        sampling_params=dict(max_new_tokens=24, temperature=0.5, top_p=1.0,
                             top_k=-1, sampling_seed=20260908),
        return_logprob=True, return_text_in_logprobs=False,
        logprob_start_len=len(prefix)-1, token_ids_logprob=[-1]))
    ids = data['output_ids']
    meta = data['meta_info']
    proposal = meta['output_token_logprobs']
    base = meta['output_token_ids_logprobs']
    assert ids and len(ids) == len(proposal) == len(base)
    for token, q, p in zip(ids, proposal, base, strict=True):
        assert q[1] == token and len(p) == 1 and p[0][1] == token
        assert all(math.isfinite(v) and v <= 1e-6 for v in [q[0], p[0][0]])
    # Verification only: independently score these few tokens at T=1. The
    # benchmark sampler still gets both probabilities from one generation call.
    scored = generate(dict(input_ids=prefix + ids,
        sampling_params=dict(max_new_tokens=0, temperature=1.0),
        return_logprob=True, return_text_in_logprobs=False, logprob_start_len=len(prefix)-1))
    original = scored['meta_info']['input_token_logprobs'][1:]
    assert [r[1] for r in original] == ids
    difference = max(abs(p[0][0] - r[0]) for p, r in zip(base, original, strict=True))
    assert difference < 0.1, f'Base scoring disagreement: {difference}'
    assert any(abs(p[0][0] - q[0]) > 1e-3 for p, q in zip(base, proposal, strict=True))
    return dict(timestamp=datetime.now(timezone.utc).isoformat(), endpoint=endpoint, model=models['data'][0]['id'],
                generated_tokens=len(ids), token_ids_aligned=True,
                proposal_temperature=0.5, native_and_proposal_distinct=True,
                max_base_logprob_rescore_difference=difference, benchmark_result=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait-seconds', type=float, default=0)
    parser.add_argument('--endpoint', default='http://127.0.0.1:8000')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = probe(args.wait_seconds, args.endpoint)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
