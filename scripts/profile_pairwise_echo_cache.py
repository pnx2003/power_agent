"""Cold-prefix transport experiment; no cache flush, labels or actor actions."""
import asyncio
import json
import math
import time
from datetime import datetime, timezone

import httpx
from tokenizers import Tokenizer

from scripts.run_research_expanded_boundary import ROOT, service


async def profile(host):
    model, path = service(host)
    tokenizer = Tokenizer.from_file(str(path+'/tokenizer.json'))
    choices = [tokenizer.encode(c, add_special_tokens=False).ids for c in 'AB']
    assert all(len(c) == 1 for c in choices)
    records = []
    async with httpx.AsyncClient(timeout=90., trust_env=False) as client:
        for repetition in range(2):
            order = ['batch', 'sequential'] if repetition == 0 else ['sequential', 'batch']
            for protocol in order:
                # Distinct early literal markers prevent measuring one protocol
                # on a prefix warmed by the other. No shared service cache reset.
                marker = f'cold_echo_profile_{host}_{repetition}_{protocol}_{time.time_ns()}'
                history = '\n'.join(f'Turn {i}: inspect file; observed size 128; task remains unfinished.' for i in range(850))
                text = (f'<|im_start|>system\n{marker}\nCompare terminal actions for eventual task success. Choose only A or B.'
                    '\n<|im_end|>\n<|im_start|>user\nWrite 2 to /app/answer.txt and inspect it.\n'
                    +history+'\nA: inspect the file. B: declare completion without inspection.'
                    '\n<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n\n')
                prefix = tokenizer.encode(text, add_special_tokens=False).ids
                inputs = [prefix+c for c in choices]
                rows = []
                started = time.monotonic()
                for batch in ([inputs] if protocol == 'batch' else [[ids] for ids in inputs]):
                    response = await client.post(f'http://109.22.128.{host}:18600/generate',
                        json=dict(input_ids=batch, logprob_start_len=[len(prefix)-1]*len(batch),
                            sampling_params=dict(max_new_tokens=1, temperature=1., top_p=1., top_k=-1,
                                sampling_seed=20261011), return_logprob=True))
                    response.raise_for_status()
                    rows.extend(response.json())
                elapsed = time.monotonic()-started
                scores = [row['meta_info']['input_token_logprobs'][-1][0] for row in rows]
                records.append(dict(host=host, model=model, repetition=repetition,
                    protocol=protocol, prefix_tokens=len(prefix), http_requests=1 if protocol=='batch' else 2,
                    prompt_tokens=sum(r['meta_info']['prompt_tokens'] for r in rows),
                    cached_tokens=sum(r['meta_info'].get('cached_tokens',0) for r in rows),
                    completion_tokens=sum(r['meta_info']['completion_tokens'] for r in rows),
                    row_cached_tokens=[r['meta_info'].get('cached_tokens',0) for r in rows],
                    p_A=1/(1+math.exp(scores[1]-scores[0])), wall_seconds=elapsed))
    return records


async def main():
    records = [r for group in await asyncio.gather(*(profile(h) for h in (153,161))) for r in group]
    summary = []
    for host in (153,161):
        totals = {}
        for protocol in ('batch','sequential'):
            rows = [r for r in records if r['host']==host and r['protocol']==protocol]
            totals[protocol] = dict(uncached_input_tokens=sum(r['prompt_tokens']-r['cached_tokens'] for r in rows),
                wall_seconds=sum(r['wall_seconds'] for r in rows), completion_tokens=sum(r['completion_tokens'] for r in rows))
        summary.append(dict(host=host, totals=totals,
            sequential_uncached_ratio=totals['sequential']['uncached_input_tokens']/totals['batch']['uncached_input_tokens'],
            sequential_wall_ratio=totals['sequential']['wall_seconds']/totals['batch']['wall_seconds']))
    path = ROOT/'artifacts/pairwise_echo_cache_profile_20261011.json'
    path.write_text(json.dumps(dict(at=datetime.now(timezone.utc).isoformat(), records=records, summary=summary,
        scope='Two balanced cold synthetic prefixes per protocol and model under live shared load. '
              'Different early diagnostic markers prevent between-protocol warming but can alter scores; '
              'not a same-prefix numerical-equivalence or benchmark reward test. No cache flushing.'),indent=2)+'\n')
    print(json.dumps(dict(report=str(path), summary=summary)))


if __name__ == '__main__':
    asyncio.run(main())
