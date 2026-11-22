import asyncio
import json

from power_agent.sentry_paper_round400 import Cycle, Playbook, Sentry
from power_agent.sentry_chat_round400 import cycles_from_messages, validate_tool_calls


def completion(value):
    return dict(choices=[dict(finish_reason='stop', message=dict(content=json.dumps(value)))],
                usage=dict(prompt_tokens=10, completion_tokens=20))


def test_author_pipeline_verifies_at_ten_and_persists_only_resolved(tmp_path):
    async def run():
        calls, events = [], []

        async def call(payload, role):
            assert payload['temperature'] == 0 and payload['max_tokens'] == 4096
            calls.append(role)
            if role == 'verifier':
                return completion(dict(status='resolved', justification='The repeated action ceased.',
                                       evidence=['A different command produced new task-relevant evidence.']))
            if role == 'playbook_update':
                return completion(dict(failure_type='progress_failure',
                    retrieval_labels=['repetition_or_looping'], subtype='repeated command',
                    trigger_pattern='Repeated command with unchanged output.',
                    repair_principle='Inspect a different relevant source of evidence.'))
            if calls.count('detector') == 1:
                return completion(dict(intervention_needed=True, failure_type='progress_failure',
                    retrieval_labels=['repetition_or_looping'], local_evidence=['same command and output'],
                    diagnosis='No new information across repeated attempts.'))
            return completion(dict(intervention_needed=False, failure_type='no_failure',
                retrieval_labels=[], local_evidence=[], diagnosis='Task-relevant progress.'))

        book = Playbook(tmp_path / 'book.json')
        engine = Sentry('Fix the tests', {'commands': 'shell'}, book, call, events.append)
        guidance = await engine.observe(Cycle('Retest', 'pytest', 'same failure'))
        assert guidance and '[SENTRY SOFT REPAIR]' in guidance
        for i in range(9):
            assert await engine.observe(Cycle('Inspect', f'cat file{i}', f'new evidence {i}')) is None
        assert calls == ['detector'] and not book.manager.entries
        await engine.observe(Cycle('Inspect', 'cat file10', 'new evidence 10'))
        assert calls[:3] == ['detector', 'verifier', 'playbook_update']
        assert len(book.manager.entries) == 1
        assert len(Playbook(tmp_path / 'book.json').manager.entries) == 1
        assert any(e.get('event', {}).get('type') == 'playbook_update' for e in events)
        await engine.finalize()

    asyncio.run(run())


def test_author_hard_repair_has_no_aux_call_and_never_learns(tmp_path):
    async def run():
        async def call(payload, role):
            raise AssertionError('Schema-invalid actions should use author deterministic hard routing')
        book = Playbook(tmp_path / 'book.json')
        engine = Sentry('Run a command', {'type': 'object'}, book, call)
        assert '[SENTRY HARD REPAIR]' in await engine.hard_repair('{broken', 'invalid JSON')
        await engine.observe(Cycle('Correct action', 'pwd', '/app'), terminal=True)
        assert engine.runner.guard.last_escape_result.escaped
        assert not book.manager.entries
        await engine.finalize()
    asyncio.run(run())


def test_short_recovery_does_not_update_playbook(tmp_path):
    async def run():
        async def call(payload, role):
            assert role == 'detector'
            return completion(dict(intervention_needed=True, failure_type='progress_failure',
                retrieval_labels=['planning_stall'], local_evidence=['Repeated plans, no action'],
                diagnosis='Planning without execution.'))
        book = Playbook(tmp_path / 'book.json')
        engine = Sentry('Fix code', {'commands': 'shell'}, book, call)
        await engine.observe(Cycle('Plan again', [], 'unchanged'))
        await engine.observe(Cycle('Inspect', 'ls', 'files'), terminal=True)
        await engine.finalize()
        assert not book.manager.entries and not engine.pending
    asyncio.run(run())


def test_tool_history_and_schema_are_benchmark_owned():
    messages = [dict(role='user', content='task'),
        dict(role='assistant', content='inspect', tool_calls=[dict(id='a', function=dict(name='read', arguments='{"path":"x"}'))]),
        dict(role='tool', tool_call_id='a', content='file content'),
        dict(role='assistant', content='not executed yet')]
    cycles = cycles_from_messages(messages)
    assert len(cycles) == 1 and cycles[0].observation[0]['content'] == 'file content'
    tools = [dict(type='function', function=dict(name='read', parameters=dict(type='object',
        required=['path'], properties=dict(path=dict(type='string')))))]
    assert validate_tool_calls(messages[1], tools) is None
    messages[1]['tool_calls'][0]['function']['arguments'] = '{"path":12}'
    assert validate_tool_calls(messages[1], tools)
