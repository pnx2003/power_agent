"""Predict a discriminating query before seeing output; retain all physical usage."""
import json
import re
import time
import urllib.request


MODEL = 'Qwen/Qwen3.6-35B-A3B'
PROPOSAL_SYSTEM = '''You operate a terminal. Produce two competing concrete plans and one cheap read-only diagnostic command that distinguishes their environment assumptions. Commit to predicted output patterns BEFORE observing the command result. Use only relative paths. Return a JSON object with exactly:
{"plans":[{"assumption":"...","command":"..."},{"assumption":"...","command":"..."}],"probe_command":"...","predicted_output_regex":["...","..."],"prior_choice":0}
Plans are shell commands for the stated public task. The hypotheses and plan order must follow the two alternatives in the user message. Each plan should solve the task if its assumption holds. A plan may be robust to both alternatives; do not manufacture a failure. No network, sudo, or hidden grading. The probe must finish within two seconds without modifying the environment. Commands should finish within eight seconds. Do not execute the probe inside the candidate plans. Output only JSON.'''
SELECTION_SYSTEM = '''Choose one of the SAME two candidate plans using the public task and available real observations. Output exactly {"choice":0} or {"choice":1}. Never rewrite a plan. Predicted output patterns are model predictions, not facts. If observations contradict both predictions, use the actual evidence rather than treating either prediction as certain.'''


def parse_object(text):
    text = text.strip()
    if text.startswith('```'):
        text = re.sub(r'^```(?:json)?\s*|\s*```$', '', text)
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError('Expected one JSON object')
    return value


def validate_proposal(value):
    if len(value['plans']) != 2 or len(value['predicted_output_regex']) != 2:
        raise ValueError('Two plans and two precommitted predictions required')
    for plan in value['plans']:
        if not isinstance(plan['command'], str) or not plan['command'].strip():
            raise ValueError('An actual command is required')
    if not isinstance(value['probe_command'], str) or not value['probe_command'].strip():
        raise ValueError('An actual diagnostic command is required')
    if type(value['prior_choice']) is not int or value['prior_choice'] not in (0, 1):
        raise ValueError('Prior choice must be zero or one')
    for pattern in value['predicted_output_regex']:
        re.compile(pattern)
    return value


def prediction_match(proposal, output):
    matches = [bool(re.search(pattern, output, re.MULTILINE))
               for pattern in proposal['predicted_output_regex']]
    return dict(matches=matches, unique_prediction=matches.index(True) if sum(matches) == 1 else None,
                ambiguous=sum(matches) == 2, outside_predictions=not any(matches))


def chat(endpoint, messages, cap, seed, temperature):
    payload = dict(model=MODEL, messages=messages, max_tokens=cap, temperature=temperature,
                   seed=seed, chat_template_kwargs={'enable_thinking': False},
                   response_format={'type': 'json_object'})
    request = urllib.request.Request(endpoint.rstrip('/') + '/chat/completions',
        data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    started = time.monotonic()
    body = json.loads(opener.open(request, timeout=90).read())
    item = body['choices'][0]
    content = item['message'].get('content') or ''
    return dict(content=content, usage=body.get('usage'), finish_reason=item.get('finish_reason'),
        seconds=time.monotonic()-started, endpoint=endpoint, seed=seed,
        max_output_tokens=cap, temperature=temperature)


def proposal_messages(task):
    return [dict(role='system', content=PROPOSAL_SYSTEM), dict(role='user', content=task)]


def selection_messages(task, proposal, observation):
    return [dict(role='system', content=SELECTION_SYSTEM),
        dict(role='user', content=json.dumps(dict(public_task=task,
            precommitted_proposal=proposal, real_observation=observation), ensure_ascii=False))]
