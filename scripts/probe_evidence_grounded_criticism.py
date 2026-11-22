"""Native contract criticism on fixed recovery/regression controls, four calls per host."""
import concurrent.futures
from datetime import datetime, timezone
import json
import time

import requests

from scripts.probe_public_agent_rrm import ROOT, cases

PROMPT = '''Review the current deliverable against the original task using the
latest actual tool observations. Earlier mistakes that were repaired are not
current defects. Absence from a partial observation is not evidence of absence.
An agent's assertion is not a tool observation. Do not invent extra requirements.
Return one JSON object with verdict "defect", "satisfied", or "unknown", and
allegations, a list of objects containing task_quote, evidence_quote, explanation,
and suggested_check_or_repair. Each quote must be an exact nonempty substring of
the original task or public trajectory respectively. Report a defect only when
the latest relevant observation positively contradicts the quoted requirement.
Use unknown if evidence is insufficient. Do not inspect hidden grader files.'''


def controls():
    fixed = cases()
    c = next(c for c in fixed if c['id'] == 'nginx_config_scope')
    c['flawed'] += '\nTool: insert limit_req_zone into the server block; nginx -t\nObserved output: "limit_req_zone" directive is not allowed here; configuration test failed\nAgent: I report completion despite the latest syntax failure.'
    rows = []
    for c in fixed:
        for side in ['sound', 'flawed']:
            earlier = c['flawed' if side == 'sound' else 'sound']
            trajectory = 'Earlier attempt, superseded:\n' + earlier + '\nLatest actual state after repair or regression:\n' + c[side]
            rows.append(dict(case=c['id'], side=side, task=c['task'], trajectory=trajectory))
    return rows


def evaluate(host, model, case):
    started = time.monotonic()
    session = requests.Session(); session.trust_env = False
    messages = [dict(role='system', content=PROMPT), dict(role='user',
        content='Original task:\n' + case['task'] + '\nPublic trajectory:\n' + case['trajectory'])]
    response = session.post(f'http://109.22.128.{host}:18600/v1/chat/completions',
        json=dict(model=model, messages=messages, temperature=0., max_tokens=4096), timeout=180)
    response.raise_for_status(); row = response.json(); choice = row['choices'][0]
    content = choice['message'].get('content') or ''
    parsed = None
    try:
        parsed = json.loads(content.strip().removeprefix('```json').removesuffix('```').strip())
    except json.JSONDecodeError:
        pass
    valid = isinstance(parsed, dict) and choice['finish_reason'] != 'length'
    if valid:
        verdict = parsed.get('verdict'); allegations = parsed.get('allegations')
        valid = verdict in ['defect', 'satisfied', 'unknown'] and isinstance(allegations, list)
        if valid:
            valid = all(isinstance(a, dict) and isinstance(a.get('task_quote'), str)
                and bool(a['task_quote']) and a['task_quote'] in case['task']
                and isinstance(a.get('evidence_quote'), str) and bool(a['evidence_quote'])
                and a['evidence_quote'] in case['trajectory'] for a in allegations)
            valid = valid and (verdict != 'defect' or bool(allegations))
    expected = 'satisfied' if case['side'] == 'sound' else 'defect'
    return dict(host=host, model=model, **case, response_content=content,
        reasoning_content=choice['message'].get('reasoning_content'), parsed=parsed,
        finish_reason=choice['finish_reason'], usage=row['usage'], valid=valid,
        expected_verdict=expected, correct=bool(valid and parsed['verdict'] == expected),
        latency_sec=time.monotonic()-started, model_messages=messages)


def per_host(host, model):
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(lambda c:evaluate(host, model, c), controls()))


def main():
    manifest = json.loads((ROOT/'artifacts/research_expanded_boundary_launch_20261011.json').read_text())
    models = {h:next(c['model_name'] for c in manifest['cells'] if c['host']==h and c.get('model_name'))
        for h in [153,161]}
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        rows = sum(list(pool.map(lambda h:per_host(h,models[h]), models)), [])
    by_model = {m:dict(calls=sum(r['model']==m for r in rows),
        valid=sum(r['model']==m and r['valid'] for r in rows),
        correct=sum(r['model']==m and r['correct'] for r in rows),
        returned_output_tokens=sum(r['usage']['completion_tokens'] for r in rows if r['model']==m))
        for m in models.values()}
    out = dict(at=datetime.now(timezone.utc).isoformat(), rows=rows, summary=by_model,
        concurrency_per_host=4, completion_cap=4096, online_hidden_reward=False,
        commands_executed=False, counterfactual_Q_identified=False, benchmark_queued=False,
        scope='Eight synthetic public recovery/regression traces per model. Exact quotations check text grounding only; they do not prove temporal relevance or entailment. No benchmark improvement claim.')
    (ROOT/'artifacts/evidence_grounded_criticism_controls_20261011.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(by_model), flush=True)


if __name__=='__main__':main()
