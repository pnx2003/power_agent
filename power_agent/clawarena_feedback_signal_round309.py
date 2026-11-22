"""Public ClawArena tool failures and fresh background notifications.

This adapts the terminal error detector to official ClawArena message formats.
It reads no eval files, scores, or previous-round correctness feedback.
"""
import json
import re
from power_agent.screen_feedback_signal_round167 import ERROR_LINE

CLAW_ERROR = re.compile(
    r'^(?:\[subagent error\]|\[TRUNCATED\]|'
    r'(?:CreateSubagent|RunSubagent|InspectSubagent|ListSubagents) error:|'
    r'(?:read|write|edit|grep|tool) error:|forbidden:|file not found:|not a file:|'
    r'unknown tool:|tool [^\n]+ raised:|bash timeout after |'
    r'Background subagent FAILED\.|Workflow run FAILED\.)', re.MULTILINE)
NONZERO_EXIT = re.compile(r'^exit=(-?\d+)\s*$', re.MULTILINE)
NOTIFICATIONS = re.compile(r'<task-notification>(.*?)</task-notification>', re.DOTALL)


def _strings(value):
    if isinstance(value, str):
        yield value
        try:
            decoded = json.loads(value)
        except (ValueError, TypeError):
            return
        if isinstance(decoded, (dict, list)):
            yield from _strings(decoded)
    elif isinstance(value, dict):
        for child in value.values():
            yield from _strings(child)
    elif isinstance(value, list):
        for child in value:
            yield from _strings(child)


def tool_error(messages):
    """One next-reply window; inspect only fresh tool output and notifications."""
    last = max((i for i,m in enumerate(messages) if m.get('role')=='assistant'), default=-1)
    matches = []
    for message in messages[last+1:]:
        if message.get('role')=='tool':
            contents = _strings(message.get('content', ''))
        elif message.get('role')=='user':
            # Harness can insert a user bridge for an asynchronous completion.
            # Restrict to notifications, not the task question or grade feedback.
            contents = (part for text in _strings(message.get('content', ''))
                        for part in NOTIFICATIONS.findall(text))
        else:
            continue
        for text in contents:
            match = ERROR_LINE.search(text) or CLAW_ERROR.search(text)
            if match:
                matches.append(text[match.start():match.start()+500])
            for exit_match in NONZERO_EXIT.finditer(text):
                if int(exit_match.group(1)) != 0:
                    matches.append(exit_match.group(0))
    return list(dict.fromkeys(matches))
