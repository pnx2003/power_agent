"""Select completed solutions from pre-verifier public exports only.

This module deliberately has no dependency on Harbor results or verifier files.
Selection is deterministic given the recorded model decisions; reward evaluation
belongs to a separate analysis, after the choice is frozen.
"""

import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path

import httpx


SELECT_SYSTEM = """Choose the best complete terminal-agent solution to the task.
The candidates are independent executions. Use their actual commands, source
code and terminal observations, rather than confidence, length or superficial
file checks. Review whether computations and recovered/extracted values follow
from the real input. Distinguish task-relevant execution checks from checks that
repeat an unsupported assumption. An audit verdict is a model opinion, not a
ground-truth correctness label. You have no hidden tests or reference answers.
Compare exact requested behavior with observed evidence and unresolved failures.
Prefer preserving a plausible complete solution over an unverified alternative.
Return JSON only: {"selected_candidate":"ID","reason":"concrete comparison",
"remaining_uncertainty":"what public evidence does not resolve"}.
"""


def load_public_candidates(entries):
    candidates = []
    for entry in entries:
        path = Path(entry['public_export'])
        if path.exists():
            data = json.loads(path.read_text())
            if data['candidate_id'] != entry['candidate_id']:
                raise ValueError('Public export and manifest candidate IDs differ')
            candidates.append(data)
    return candidates


async def judge_public_candidates(client, api_base, model_name, candidates, *, seed):
    response = await client.post(api_base.rstrip('/')+'/chat/completions', json=dict(
        model=model_name.removeprefix('openai/'), temperature=.6, seed=seed,
        max_tokens=16384, chat_template_kwargs={'enable_thinking': True},
        messages=[dict(role='system', content=SELECT_SYSTEM),
                  dict(role='user', content=json.dumps(dict(
                      task=candidates[0]['task'], candidates=[dict(
                          candidate_id=c['candidate_id'],
                          public_evidence_excerpt=public_excerpt(c)) for c in candidates]),
                      ensure_ascii=False))],
    ), timeout=300)
    response.raise_for_status()
    data = response.json()
    # Preserve returned usage even if parsing the decision fails.
    record = dict(usage=data.get('usage', {}),
                  content=data['choices'][0]['message'].get('content') or '',
                  reasoning=data['choices'][0]['message'].get('reasoning_content'))
    try:
        from power_agent.public_trajectory_tts import parse_public_json
        decision = parse_public_json(record['content'])
        if decision.get('selected_candidate') not in {c['candidate_id'] for c in candidates}:
            raise ValueError('Public selector chose an unavailable candidate')
        record['decision'] = decision
    except (ValueError, TypeError) as error:
        record['error'] = type(error).__name__
    return record


def public_excerpt(candidate):
    from power_agent.power_selection import clipped
    return clipped(json.dumps({k:v for k,v in candidate.items()
                               if k not in ('task', 'exported_at')}, ensure_ascii=False), 80000)


async def select_public_task(entries, api_base, model_name, output, *, allow_missing=False):
    output = Path(output)
    if output.exists():
        return json.loads(output.read_text())
    candidates = sorted(load_public_candidates(entries), key=lambda c:c['candidate_id'])
    if not candidates or (len(candidates) != len(entries) and not allow_missing):
        return None
    choices = []
    records = []
    async with httpx.AsyncClient() as client:
        if len(candidates) > 1:
            for order, seed in [(candidates, 2026107201), (list(reversed(candidates)), 2026107202)]:
                try:
                    record = await judge_public_candidates(client, api_base, model_name, order, seed=seed)
                except httpx.HTTPError as error:
                    record = dict(error=type(error).__name__, returned_usage_unknown=True)
                records.append(record)
                if 'decision' in record:
                    choices.append(record['decision']['selected_candidate'])
            if len(choices) == 2 and choices[0] != choices[1]:
                finalists = [c for c in candidates if c['candidate_id'] in choices]
                try:
                    record = await judge_public_candidates(client, api_base, model_name,
                                                           finalists, seed=2026107203)
                except httpx.HTTPError as error:
                    record = dict(error=type(error).__name__, returned_usage_unknown=True)
                records.append(record)
                if 'decision' in record:
                    choices.append(record['decision']['selected_candidate'])
    selected_id = choices[-1] if choices else candidates[0]['candidate_id']
    selected = next(e for e in entries if e['candidate_id'] == selected_id)
    decision = dict(
        selected_candidate=selected_id, selected_trial=selected['trial_name'],
        selected_public_export=selected['public_export'],
        frozen_at=datetime.now(timezone.utc).isoformat(),
        policy='two order-reversed listwise judgments; third judgment on disagreement',
        status='public_selection' if choices else ('only_available' if len(candidates)==1 else 'fallback_first'),
        expected_candidates=len(entries), available_candidates=len(candidates),
        missing_candidates=[e['candidate_id'] for e in entries
                            if e['candidate_id'] not in {c['candidate_id'] for c in candidates}],
        reads=['agent/public_candidate.json'], hidden_rewards_used=False,
        calls=records,
        selection_output_tokens=sum(r.get('usage', {}).get('completion_tokens', 0) for r in records),
        selection_input_tokens=sum(r.get('usage', {}).get('prompt_tokens', 0) for r in records),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary=output.with_suffix('.tmp')
    temporary.write_text(json.dumps(decision, ensure_ascii=False, indent=2)+'\n')
    temporary.replace(output)
    return decision


async def select_ready(manifest, api_base, model_name, selection_dir, *, allow_missing=False):
    decisions = {}
    # A single selector call at a time avoids launching many additional requests.
    for task, entries in manifest.items():
        result = await select_public_task(entries, api_base, model_name,
                                         Path(selection_dir)/(task+'.json'), allow_missing=allow_missing)
        if result is not None:
            decisions[task] = result
    return decisions
