"""Reconstruct sampling state from visible tool history during gateway handoff."""
import json


def install(adapter):
    original = adapter.plan

    def plan(messages):
        root = next((m.get('content') for m in messages if m.get('role') == 'user'), None)
        key = json.dumps(root, ensure_ascii=False, sort_keys=True)
        if key not in adapter.conversations:
            # Each historical assistant request saw the preceding tool cycle.
            # The adapter's tool-id deduplication also covers the final prefix.
            for index, message in enumerate(messages):
                if message.get('role') == 'assistant':
                    original(messages[:index])
        return original(messages)

    adapter.plan = plan
