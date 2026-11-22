"""Compact, fixed experience context from terminal SFT tool interactions."""

from collections import Counter
import json
import math
from pathlib import Path
import re

from power_agent.reference_context import normalized, tokens


ERROR = re.compile(r'Traceback|\b\w*(?:Error|Exception):|\berror:|command not found|'
                   r'No such file or directory|exit_code=[1-9]\d*|\bFAILED\b')
VERIFY = re.compile(r'pytest|unittest|--version|assert\b|verify|check|test|diff\b', re.I)
STOP = set('the and for with this that from task should must have will can all file files '
           'use using output input please solve need into only which when then each your '
           'there these those before after make sure also script create directory'.split())


def words(text):
    return tokens(text)-STOP


def excerpt(text, limit):
    text = re.sub(r'\n{3,}', '\n\n', text).strip()
    if len(text) <= limit:
        return text
    match = ERROR.search(text)
    if match:
        start = max(0, match.start()-limit//4)
        return ('…' if start else '')+text[start:start+limit-2]+'…'
    head = limit*2//3
    return text[:head]+'\n…\n'+text[-(limit-head-3):]


def assistant_action(message):
    """Handle OpenAI bash calls and Terminus JSON commands without running them."""
    content = message.get('content') or ''
    decision = message.get('reasoning_content') or content
    calls = message.get('tool_calls') or []
    if calls:
        commands = []
        for call in calls:
            args = call['function']['arguments']
            if isinstance(args, str):
                args = json.loads(args)
            commands.append(args.get('command', json.dumps(args)))
        command_text = '\n'.join(commands)
        return decision, command_text, 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT' in command_text
    clean = re.sub(r'<think>.*?</think>', '', content, flags=re.S).strip()
    start = clean.find('{')
    if start < 0:
        return decision, '', 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT' in content
    try:
        payload, _ = json.JSONDecoder().raw_decode(clean[start:])
    except json.JSONDecodeError:
        return decision, '', False
    if not isinstance(payload, dict):
        return decision, '', False
    decision = '\n'.join(str(payload[k]) for k in ('analysis', 'plan') if payload.get(k))
    command_list = payload.get('commands') or []
    if isinstance(command_list, str):
        command_list = [command_list]
    commands = '\n'.join(c if isinstance(c, str) else (c.get('keystrokes') or '')
                         for c in command_list)
    return decision, commands, payload.get('task_complete') is True


def task_instruction(row, messages):
    if row.get('query'):
        return row['query'].strip()
    first = next(m['content'] for m in messages if m['role'] == 'user')
    if 'Task Description:\n' in first:
        return first.split('Task Description:\n', 1)[1].split('\nCurrent terminal state:', 1)[0].strip()
    return first.removeprefix('Please solve this task:\n\n').strip()


def transitions(messages):
    result = []
    feedback_before = ''
    completion_marker = False
    for index, message in enumerate(messages):
        if message['role'] != 'assistant':
            continue
        decision, action, complete = assistant_action(message)
        completion_marker |= complete
        observations = []
        for following in messages[index+1:]:
            if following['role'] == 'assistant':
                break
            if following['role'] in ('user', 'tool'):
                observations.append(following.get('content') or '')
        feedback_after = '\n'.join(observations)
        if action and feedback_after:
            kind = ('recovery' if ERROR.search(feedback_before) else
                    'verification_action' if VERIFY.search(action) else 'action')
            result.append(dict(message_index=index, kind=kind,
                               feedback_before=feedback_before, decision=decision,
                               action=action, feedback_after=feedback_after))
        feedback_before = feedback_after
    return result, completion_marker


def experience_segments(steps):
    if not steps:
        return []
    # A late action plus error-response and verification examples capture more
    # than repeated opening directory listings. Labels describe the command,
    # not a verifier reward.
    chosen = [steps[-1]]
    recovery = [s for s in steps if s['kind'] == 'recovery']
    verification = [s for s in steps if s['kind'] == 'verification_action']
    for candidates in (recovery, verification):
        if candidates and candidates[-1] not in chosen:
            chosen.append(candidates[-1])
    if len(chosen) < 3 and steps[0] not in chosen:
        chosen.append(steps[0])
    segments = []
    for step in sorted(chosen, key=lambda s: s['message_index']):
        parts = [f"Historical {step['kind']} at message {step['message_index']}:"]
        if step['kind'] == 'recovery':
            parts.append('Earlier feedback: '+excerpt(step['feedback_before'], 350))
        parts.extend(['Decision: '+excerpt(step['decision'], 450),
                      'Action: '+excerpt(step['action'], 450),
                      'Observed feedback: '+excerpt(step['feedback_after'], 400)])
        segments.append(dict(kind=step['kind'], message_index=step['message_index'],
                             text='\n'.join(parts)))
    return segments


class TrainingTrajectoryContext:
    """Load once, retrieve two independent training tasks, freeze for the MH run."""
    def __init__(self, path, mode='cross_task', max_chars=4096):
        if mode != 'cross_task' or max_chars < 512:
            raise ValueError('training memories require cross_task and max_chars >=512')
        data = json.loads(Path(path).read_text())
        if data.get('scope') != 'terminal_training_trajectories':
            raise ValueError('use an index built from terminal training rollouts')
        self.records = data['records']
        self.mode, self.max_chars = mode, max_chars
        self.terms = [Counter(words(r['instruction']+' '+r.get('search_terms', '')))
                      for r in self.records]
        frequency = Counter(w for terms in self.terms for w in terms)
        n = len(self.records)
        self.idf = {w: math.log(1+(n-f+.5)/(f+.5)) for w, f in frequency.items()}
        self.lengths = [sum(t.values()) for t in self.terms]
        self.average_length = sum(self.lengths)/max(1, n)

    def select(self, instruction):
        query, query_words = normalized(instruction), words(instruction)
        ranked = []
        for i, (record, terms, length) in enumerate(zip(self.records, self.terms, self.lengths)):
            if normalized(record['instruction']) in query:
                continue
            score = sum(self.idf[w]*terms[w]*2.2/
                        (terms[w]+1.2*(.25+.75*length/max(1, self.average_length)))
                        for w in query_words & terms.keys())
            if score:
                ranked.append((score, i))
        if not ranked:
            return '', []
        selected = [self.records[i] for _, i in sorted(ranked, reverse=True)[:2]]
        header = ('\n\nExperiences from independent terminal training tasks:\n'
                  'Adapt the decisions to the current requirements and actual files. '
                  'Paths, outputs and completion claims below describe past environments. '
                  'Use the current response format. Verify current results using live tools.\n')
        quota = (self.max_chars-len(header))//len(selected)
        blocks, metadata = [], []
        for record in selected:
            intro = f"\nTraining source: {record['source']}\nQuality: {record['quality']}\n"
            intro += 'Past task: '+excerpt(record['instruction'], min(400, quota//3))+'\n'
            segments = record['segments']
            # Keep a whole error/action/feedback unit whenever the budget permits.
            priority = sorted(segments, key=lambda s: (s['kind'] != 'recovery',
                                                       s['kind'] != 'verification_action'))
            body = '\n\n'.join(s['text'] for s in priority)
            blocks.append((intro+body)[:quota])
            metadata.append(dict(task_name=record['task_name'], source=record['source'],
                                 quality=record['quality'], same_task=False,
                                 trajectory=record['trajectory']))
        return header+''.join(blocks), metadata
