"""Completed retry batches may still contain tasks that no worker admitted."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import run_clawarena_method_round325 as runner


class QueueTests(unittest.TestCase):
    def prepare(self, path, controller_phase='finished', row_phase='queued'):
        (path/'manifest.json').write_text(json.dumps(dict(rows=[dict(phase=row_phase)])))
        (path/'retry_controller_round315.json').write_text(json.dumps(dict(phase=controller_phase)))
        (path/'admission_finished_retry_round315.json').write_text('{}')

    def test_finished_controller_with_unadmitted_tasks_releases_queue(self):
        class Response:
            def json(self):
                return dict(active=dict(base=0, thought05=0))
        with tempfile.TemporaryDirectory() as directory, patch.object(runner.httpx, 'get', return_value=Response()):
            path = Path(directory)
            self.prepare(path)
            ready, counts = runner.predecessor_ready(path)
            self.assertTrue(ready)
            self.assertEqual(counts, dict(queued=1))

    def test_pending_retry_wave_still_holds_queue(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            self.prepare(path)
            (path/'repair_followthrough_active_round320.json').write_text('{}')
            self.assertFalse(runner.predecessor_ready(path)[0])

    def test_running_task_still_holds_queue(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            self.prepare(path, row_phase='running')
            self.assertFalse(runner.predecessor_ready(path)[0])

    def test_controller_must_have_finished(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            self.prepare(path, controller_phase='running')
            self.assertFalse(runner.predecessor_ready(path)[0])


if __name__ == '__main__':
    unittest.main()
