"""Keep model-native thinking across ClawArena's tool-result round trips."""
import copy
import json
from pathlib import Path


class ReasoningHistory:
    def __init__(self, journal):
        self.journal = Path(journal)
        self.replies = {}
        if self.journal.exists():
            with self.journal.open() as stream:
                for line in stream:
                    if not line.endswith('\n'):
                        break
                    self._remember(json.loads(line))

    def _remember(self, record):
        for call_id in record['call_ids']:
            self.replies[(record['arm'], record['role'], call_id)] = record['reasoning_content']

    def restore(self, messages, arm, role):
        restored = 0
        result = copy.deepcopy(messages)
        for message in result:
            if message.get('role') != 'assistant' or message.get('reasoning_content'):
                continue
            for call in message.get('tool_calls') or []:
                reasoning = self.replies.get((arm, role, call['id']))
                if reasoning:
                    message['reasoning_content'] = reasoning
                    restored += 1
                    break
        return result, restored

    def remember(self, arm, role, message):
        calls = message.get('tool_calls') or []
        reasoning = message.get('reasoning_content')
        if not calls or not reasoning:
            return
        record = dict(arm=arm, role=role, call_ids=[c['id'] for c in calls],
                      reasoning_content=reasoning)
        self._remember(record)
        with self.journal.open('a') as stream:
            stream.write(json.dumps(record, ensure_ascii=False)+'\n')
