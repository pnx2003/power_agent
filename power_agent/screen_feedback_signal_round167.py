"""Read newly visible terminal lines, including capture-pane updates."""
from dataclasses import dataclass
from difflib import SequenceMatcher
import re


ERROR_LINE = re.compile(
    r'^(?:Traceback \(most recent call last\):|[\w.]+(?:Error|Exception):|'
    r'(?:bash|sh|/bin/(?:ba)?sh):.*(?:not found|syntax error)|'
    r'(?:ERROR|Error|error):|FAILED(?:\s|$)|FAIL(?:\s|$)|Segmentation fault)', re.MULTILINE)


@dataclass
class ScreenFeedbackSignal:
    screen: str = ''

    def update(self, observation):
        marker = 'New Terminal Output:'
        if observation.startswith('Current Terminal Screen:'):
            body = observation.removeprefix('Current Terminal Screen:').lstrip('\n')
            screen, _, incremental = body.partition(marker)
            before, after = self.screen.splitlines(), screen.strip('\n').splitlines()
            added = [line for kind, _, _, start, end in SequenceMatcher(None, before, after, autojunk=False).get_opcodes()
                     if kind in ('insert', 'replace') for line in after[start:end]]
            latest = '\n'.join(added) + '\n' + incremental
            self.screen = screen.strip('\n')
        else:
            incremental = observation.removeprefix(marker).lstrip('\n')
            latest = incremental
        # Incremental output can follow the pane capture. Keep its nonoverlapping
        # suffix so the next capture cannot treat those same lines as new again.
        before, tail = self.screen.splitlines(), incremental.strip('\n').splitlines()
        overlap = next((n for n in range(min(len(before), len(tail)), 0, -1)
                        if before[-n:] == tail[:n]), 0)
        self.screen = '\n'.join((before + tail[overlap:])[-2000:])
        recovery = bool(ERROR_LINE.search(latest))
        return dict(temperature=1. if recovery else .6, presence_penalty=1.5 if recovery else 0.), recovery, latest
