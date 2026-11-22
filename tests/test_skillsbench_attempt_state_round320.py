import json
from pathlib import Path
import tempfile
import unittest

from power_agent.skillsbench_attempt_state_round320 import retire_lost_attempt

class AttemptStateTests(unittest.TestCase):
    def test_replacement_vm_starts_fresh_without_touching_old_launch(self):
        with tempfile.TemporaryDirectory() as root:
            local=Path(root)/'trials/base/quantum/attempt1';local.mkdir(parents=True)
            launch={'session_id':'lost-vm','remote_pid':'123','command':['original']}
            (local/'launch.json').write_text(json.dumps(launch))
            row=dict(arm='base',task='quantum',attempts=[],attempt_limit=1)
            result=retire_lost_attempt(row,root,'new-vm')
            self.assertFalse(result['valid'])
            self.assertEqual(row['attempts'],[result])
            self.assertEqual(row['attempt_limit'],2)
            self.assertEqual(json.loads((local/'launch.json').read_text()),launch)
            self.assertIsNone(retire_lost_attempt(row,root,'new-vm'))
            self.assertEqual(len(row['attempts']),1)

    def test_same_vm_keeps_running_attempt(self):
        with tempfile.TemporaryDirectory() as root:
            local=Path(root)/'trials/base/quantum/attempt1';local.mkdir(parents=True)
            (local/'launch.json').write_text(json.dumps({'session_id':'original-vm'}))
            row=dict(arm='base',task='quantum',attempts=[],attempt_limit=2)
            self.assertIsNone(retire_lost_attempt(row,root,'original-vm'))
            self.assertEqual(row['attempts'],[])

if __name__=='__main__':unittest.main()
