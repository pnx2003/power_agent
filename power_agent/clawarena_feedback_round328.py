"""Opt-in feedback coverage extension for observed FFmpeg failure messages.

Kept separate from the registered round309 detector: this changes intervention
decisions and requires its own method version, unlike the cost-only correction.
"""
import re

from power_agent.clawarena_feedback_signal_round309 import tool_error as original_tool_error
from power_agent.clawarena_feedback_signal_round309 import _strings, NOTIFICATIONS

FFMPEG_FAILURE=re.compile(
    r'^(?:\[[^\]\n]+\]\s+)?Error (?:opening output files?|initializing the muxer|selecting an encoder)\b[^\n]*',
    re.MULTILINE)
BASH_RESULT=re.compile(r'^exit=-?\d+\s*$',re.MULTILINE)


def tool_error(messages):
    errors=original_tool_error(messages)
    last=max((i for i,m in enumerate(messages) if m.get('role')=='assistant'),default=-1)
    for message in messages[last+1:]:
        if message.get('role')=='tool':
            texts=_strings(message.get('content',''))
        elif message.get('role')=='user':
            texts=(part for text in _strings(message.get('content',''))
                   for part in NOTIFICATIONS.findall(text))
        else:
            continue
        for text in texts:
            if BASH_RESULT.search(text) and '--- stdout ---' in text:
                errors.extend(m.group(0) for m in FFMPEG_FAILURE.finditer(text))
    return list(dict.fromkeys(errors))
