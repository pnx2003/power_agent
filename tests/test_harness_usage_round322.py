"""A staged reply must not report repeated prefills as agent context."""
import unittest
from unittest.mock import patch

from scripts import clawarena_paired_proxy_round307 as core
from power_agent.responses_compat_round310 import response_object


class HarnessUsageTests(unittest.IsolatedAsyncioTestCase):
    async def run_reply(self, arm, long_thought=False):
        class Tokenizer:
            def apply_chat_template(self, *args, **kwargs):
                return [42] * 100

            def decode(self, *args, **kwargs):
                return 'done'

        class Parser:
            def __init__(self, **kwargs):
                pass

            def parse_non_stream(self, text):
                return '', text

        calls = []
        records = []

        async def physical(client, path, payload, audit):
            phase = audit['phase']
            calls.append(payload)
            if phase == 'short_thought':
                ids = [43] * 8192 if long_thought else [43, core.THINK_END]
            elif phase == 'long_thought':
                ids = [43, core.THINK_END]
            else:
                ids = [44, core.EOS[0]]
            return dict(meta_info=dict(
                prompt_tokens=len(payload['input_ids']),
                completion_tokens=len(ids),
                cached_tokens=80 if len(calls) == 1 else len(payload['input_ids']),
                output_token_logprobs=[[0, token, None] for token in ids],
                finish_reason=dict(type='length' if len(ids) == 8192 else 'stop')))

        with patch.object(core, 'TOKENIZER', Tokenizer()), \
             patch.object(core, 'ReasoningParser', Parser), \
             patch.object(core, 'physical', physical), \
             patch.object(core, 'emit', lambda name, record: records.append(record)):
            result = await core.manager(None, dict(
                messages=[dict(role='user', content='Continue.')],
                max_completion_tokens=9000), arm, {})
        return result, records[-1], calls

    async def test_two_stage_reply_reports_one_input_and_all_output(self):
        result, record, calls = await self.run_reply('thought05')
        self.assertEqual(len(calls), 2)
        self.assertEqual(result['usage'], dict(
            prompt_tokens=100, completion_tokens=4, total_tokens=104,
            prompt_tokens_details=dict(cached_tokens=80)))
        self.assertEqual(record['physical_usage']['prompt_tokens'], 202)
        response = response_object(result, {})
        self.assertEqual(response['usage']['input_tokens'], 100)
        self.assertEqual(response['usage']['input_tokens_details']['cached_tokens'], 80)

    async def test_long_thought_continuation_is_not_another_context(self):
        result, record, calls = await self.run_reply('thought05', long_thought=True)
        self.assertEqual(len(calls), 3)
        self.assertEqual(result['usage']['prompt_tokens'], 100)
        self.assertEqual(result['usage']['completion_tokens'], 8196)
        self.assertEqual(result['usage']['total_tokens'], 8296)
        self.assertEqual(record['physical_usage']['prompt_tokens'], 16686)
        self.assertEqual(calls[-1]['input_ids'][:100], [42] * 100)

    async def test_base_keeps_single_request_usage(self):
        result, record, calls = await self.run_reply('base')
        self.assertEqual(len(calls), 1)
        self.assertEqual(result['usage']['prompt_tokens'], 100)
        self.assertEqual(result['usage']['completion_tokens'], 2)
        self.assertEqual(record['physical_usage']['prompt_tokens'], 100)


if __name__ == '__main__':
    unittest.main()
