"""Cross-model queue must preserve the protocol while changing model identity."""
import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from scripts import run_qwen36_progress_round378 as queue


class QueueContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = queue.read(queue.R/'plan.json')

    def test_full_task_inventories(self):
        self.assertEqual({k:len(v) for k,v in self.plan['tasks'].items()},
                         dict(terminalbench=89, skillsbench=81, clawarena=19))

    def test_all_terminal_templates_keep_budgets(self):
        old = queue.read(queue.FROZEN/'terminal_source/templates.json')
        new = queue.read(queue.R/'terminal_source/templates.json')
        for task, expected in old.items():
            expected = copy.deepcopy(expected)
            expected['agent']['model_name'] = 'openai/'+queue.MODEL
            expected['agent']['kwargs']['llm_kwargs']['tokenizer_path'] = str(queue.MODEL_PATH)
            expected['environment']['kwargs']['session_create_min_interval_sec'] = 3
            self.assertEqual(new[task], expected, task)

    def test_no_qwen35_gateway_identity(self):
        for filename in ['scripts/clawarena_paired_proxy_round307.py',
                         'scripts/run_skillsbench_official_round310.py']:
            text = (queue.R/'gateway_source'/filename).read_text()
            self.assertIn('Qwen3.6-35B-A3B', text)
            self.assertNotIn('Qwen3.5-35B-A3B', text)

    def test_method_bytes_reused(self):
        for filename in ['power_agent/progress_sampling_round355.py',
                         'power_agent/clawarena_progress_round371.py']:
            self.assertEqual((queue.R/'gateway_source'/filename).read_bytes(),
                             (queue.FROZEN/'gateway_source'/filename).read_bytes())

    def test_proxy_variables_removed(self):
        with patch.dict(queue.os.environ, http_proxy='local-test', https_proxy='local-test'):
            env = queue.environment()
        for key in ['http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY']:
            self.assertNotIn(key, env)

    def test_wrong_model_endpoint_rejected(self):
        class Response:
            def raise_for_status(self): pass
            def json(self): return dict(model_path='/models/Qwen3.5-35B-A3B')
        with patch('httpx.Client') as client:
            client.return_value.__enter__.return_value.get.return_value = Response()
            with self.assertRaisesRegex(RuntimeError, 'not serving'):
                queue.verify_endpoints(['http://127.0.0.1:18620'])


if __name__=='__main__':
    unittest.main()
