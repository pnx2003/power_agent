"""Exercise the actual author pipeline with a served model; no benchmark grade."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from power_agent.sentry_paper_round400 import Cycle, Playbook, Sentry


async def run(args):
    import httpx
    from power_agent.native_request_slots_round348 import native_request_slot
    args.output.mkdir(parents=True, exist_ok=True)
    events, calls = [], []
    headers = {}
    if os.environ.get('OPENAI_API_KEY'):
        headers['Authorization'] = 'Bearer ' + os.environ['OPENAI_API_KEY']
    async with httpx.AsyncClient(trust_env=False, timeout=240, headers=headers) as client:
        async def call(payload, role):
            body = dict(payload, model=args.model)
            async with native_request_slot(args.backend, 'sentry-author-canary', len(calls)):
                response = await client.post(args.backend.rstrip('/') + '/v1/chat/completions', json=body)
                response.raise_for_status()
                data = response.json()
            calls.append(dict(component=role, usage=data.get('usage'),
                              finish_reason=data['choices'][0]['finish_reason']))
            (args.output / 'calls.json').write_text(json.dumps(calls, indent=2))
            return data
        book = Playbook(args.output / 'playbook.json')
        engine = Sentry('Find the cause of the failing test and fix it.',
            {'action': 'a shell command'}, book, call, events.append)
        hard = await engine.hard_repair('{malformed', 'Action is not valid JSON.')
        assert hard and '[SENTRY HARD REPAIR]' in hard
        # Finish the hard repair without initiating a soft diagnosis yet.
        await engine.observe(Cycle('Inspect tests', 'pytest -q', 'one test failed'), terminal=True)
        hard_verified = engine.runner.guard.last_escape_result.escaped
        await engine.finalize()
        engine = Sentry('Find the cause of the failing test and fix it.',
            {'action': 'a shell command'}, book, call, events.append)
        guidance = None
        for _ in range(5):
            guidance = await engine.observe(Cycle('Run the same command without changing code.',
                'pytest -q', 'FAILED test_total: expected 4 but got 3. Same failure, no changes.'))
            if guidance:
                break
        soft_triggered = guidance is not None
        if soft_triggered:
            for i in range(10):
                await engine.observe(Cycle('Inspect and correct a new relevant issue.',
                    f'inspect_source_and_tests step_{i}',
                    f'New relevant evidence at step {i}: replaced incorrect total formula and checked its caller.'),
                    terminal=(i == 9))
        await engine.finalize()
        (args.output / 'events.json').write_text(json.dumps(events, indent=2, ensure_ascii=False))
        result = dict(author_code=True, hard_repair_verified=hard_verified,
            soft_repair_triggered=soft_triggered, learned_entries=len(book.manager.entries),
            components=[x['component'] for x in calls],
            usage={key:sum((x['usage'] or {}).get(key, 0) for x in calls)
                   for key in ['prompt_tokens', 'completion_tokens', 'total_tokens']},
            synthetic_public_trajectory=True, benchmark_score=False)
        (args.output / 'result.json').write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--backend', default='http://127.0.0.1:18600')
    parser.add_argument('--model', default='Qwen/Qwen3.5-35B-A3B')
    parser.add_argument('--output', type=Path, required=True)
    asyncio.run(run(parser.parse_args()))
