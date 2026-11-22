"""Test the official ClawArena history round trip, keeping its harness intact."""
import importlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx
from clawarena_team.agent.harness import AgentHarness, HarnessTurn
from clawarena_team.provider import openai_compat
from clawarena_team.types import ModelConfig

from power_agent.clawarena_history_round324 import ReasoningHistory


def completion(call_id='read-one'):
    return dict(id='reply', object='chat.completion', created=1, model='Qwen/Qwen3.5-35B-A3B',
        choices=[dict(index=0, finish_reason='tool_calls', message=dict(role='assistant',
            content='Reading the file.', reasoning_content='Inspect the input before deciding.',
            tool_calls=[dict(id=call_id, type='function',
                function=dict(name='Read', arguments='{"file_path":"/workspace/input.txt"}'))]))],
        usage=dict(prompt_tokens=100, completion_tokens=20, total_tokens=120))


def harness_messages():
    harness = object.__new__(AgentHarness)
    harness.turns = [HarnessTurn(role='user', content='Read the input.'),
        HarnessTurn(role='assistant', content='Reading the file.', tool_calls=[dict(
            id='read-one', name='Read', arguments=dict(file_path='/workspace/input.txt'))]),
        HarnessTurn(role='tool_result', content='input data', tool_call_id='read-one')]
    return harness._provider_messages()


class HistoryTests(unittest.IsolatedAsyncioTestCase):
    async def test_official_provider_drops_native_reasoning(self):
        data = completion()

        class Client:
            def __init__(self, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                pass

            async def post(self, url, **kwargs):
                return httpx.Response(200, json=data, request=httpx.Request('POST', url))

        provider = openai_compat.OpenAICompatProvider(ModelConfig(
            provider='openai_compat', model_id=data['model'], api_base='http://provider'))
        with patch.object(openai_compat.httpx, 'AsyncClient', Client):
            response = await provider.chat(messages=[dict(role='user', content='Read.')])
        self.assertNotIn('reasoning_content', response)
        self.assertNotIn('reasoning_content', harness_messages()[1])

    async def test_history_survives_restart_and_native_template_retains_it(self):
        from scripts import clawarena_paired_proxy_round307 as core
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'history.jsonl'
            history = ReasoningHistory(path)
            history.remember('thought05', 'main', completion()['choices'][0]['message'])
            history = ReasoningHistory(path)
            messages, restored = history.restore(harness_messages(), 'thought05', 'main')
            self.assertEqual(restored, 1)
            self.assertEqual(messages[1]['content'], 'Reading the file.')
            self.assertEqual(messages[1]['reasoning_content'], 'Inspect the input before deciding.')
            # The native manager decodes JSON arguments before applying Qwen's template.
            for call in messages[1]['tool_calls']:
                call['function']['arguments'] = json.loads(call['function']['arguments'])
            rendered = core.TOKENIZER.apply_chat_template(messages, tokenize=False,
                add_generation_prompt=True, enable_thinking=True)
            self.assertIn('Inspect the input before deciding.', rendered)
            messages.append(dict(role='user', content='Next question.'))
            rendered = core.TOKENIZER.apply_chat_template(messages, tokenize=False,
                add_generation_prompt=True, enable_thinking=True)
            self.assertNotIn('Inspect the input before deciding.', rendered)
            for arm, role in [('base', 'main'), ('thought05', 'pool')]:
                _, restored = history.restore(harness_messages(), arm, role)
                self.assertEqual(restored, 0)

    async def test_gateway_restores_main_and_pool_without_changing_pool_sampling(self):
        with patch.dict(os.environ, {'CLAW_PAIRED_DEST':
                '/cpfs01/pnx/power_agent/artifacts/clawarena_team_paired_round314_20261019'}):
            gateway = importlib.import_module('scripts.clawarena_paired_proxy_round314')
        seen = []

        async def acquire(arm):
            return 'http://backend'

        async def release(backend):
            pass

        async def manager(client, body, arm, audit):
            seen.append(body)
            gateway.transport.generated_context.get().extend([42, gateway.transport.core.THINK_END, 43])
            return completion()

        async def physical(client, path, body, audit):
            seen.append(body)
            self.assertEqual(path, '/v1/chat/completions')
            self.assertEqual((body['temperature'], body['presence_penalty']), (.6, 0.))
            return completion()

        class Request:
            def __init__(self, body):
                self.body = body

            async def json(self):
                return self.body

        with tempfile.TemporaryDirectory() as directory, \
             patch.object(gateway, 'history', ReasoningHistory(Path(directory)/'history.jsonl')), \
             patch.object(gateway.transport, 'acquire_backend', acquire), \
             patch.object(gateway.transport, 'release_backend', release), \
             patch.object(gateway.transport.core, 'manager', manager), \
             patch.object(gateway.transport.core, 'physical', physical), \
             patch.object(gateway.transport.core, 'emit'):
            for arm in ('base', 'thought05'):
                for role in ('main', 'pool'):
                    first = await gateway.chat(arm, role, Request(dict(messages=[
                        dict(role='user', content='Read the input.')], max_tokens=512)))
                    if role == 'main':
                        usage = json.loads(first.body)['usage']
                        self.assertEqual(usage['completion_tokens_details']['reasoning_tokens'], 1)
                    await gateway.chat(arm, role, Request(dict(messages=harness_messages(), max_tokens=512)))
                    self.assertEqual(seen[-1]['messages'][1]['reasoning_content'],
                                     'Inspect the input before deciding.')


if __name__ == '__main__':
    unittest.main()
