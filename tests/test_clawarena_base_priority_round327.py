"""A priority Base must own its model replica without doubling admission slots."""
import json
from pathlib import Path
import signal
import tempfile
from unittest import TestCase
from unittest.mock import Mock,patch

from scripts import run_clawarena_base_priority_round327 as priority


class PartitionTests(TestCase):
    def test_remote_replica_is_removed_and_drained_before_new_watcher_starts(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            original=root/'original.json';private=root/'private.json';partition=root/'partition.json'
            original.write_text(json.dumps(dict(phase='ready',backend=priority.BACKEND)))
            responses=[dict(backends=['local'],backend_active={priority.BACKEND:1}),
                       dict(backends=['local'],backend_active={priority.BACKEND:0})]
            def health(*args,**kwargs):
                self.assertEqual(json.loads(original.read_text())['phase'],'reserved_for_priority_base_round327')
                return Mock(json=lambda:responses.pop(0))
            def spawn(*args,**kwargs):
                self.assertFalse(responses)
                return Mock(pid=999)
            with patch.object(priority,'ORIGINAL',original),patch.object(priority,'PRIVATE',private), \
                 patch.object(priority,'PARTITION',partition),patch.object(priority,'D',root), \
                 patch.object(priority,'watcher_pid',return_value=123),patch.object(priority.os,'kill') as kill, \
                 patch.object(priority.httpx,'get',side_effect=health),patch.object(priority.time,'sleep'), \
                 patch.object(priority.subprocess,'Popen',side_effect=spawn):
                result=priority.reserve()
            kill.assert_called_once_with(123,signal.SIGSTOP)
            self.assertEqual(result['phase'],'reserved')
            self.assertEqual(result['private_watcher_pid'],999)

    def test_release_restores_original_readiness_and_disables_private_admission(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            original=root/'original.json';private=root/'private.json';partition=root/'partition.json'
            private.write_text(json.dumps(dict(phase='ready',backend=priority.BACKEND)))
            partition.write_text(json.dumps(dict(phase='reserved',watcher_pid=123,private_watcher_pid=999)))
            with patch.object(priority,'ORIGINAL',original),patch.object(priority,'PRIVATE',private), \
                 patch.object(priority,'PARTITION',partition),patch.object(priority.os,'kill'):
                priority.release()
                priority.release()
            self.assertEqual(json.loads(original.read_text())['phase'],'ready')
            self.assertEqual(json.loads(private.read_text())['phase'],'released')
            self.assertEqual(json.loads(partition.read_text())['phase'],'released')
