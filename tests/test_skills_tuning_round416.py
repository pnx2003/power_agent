"""Check actual policy deltas and admission conditions for the tuning run."""
from dataclasses import asdict
from pathlib import Path
import tempfile
import types
import time
import unittest
from unittest.mock import patch

from power_agent import progress_sampling_round355 as sampling
from power_agent.skills_tuning_round416 import CANDIDATES, MAIN, install
from scripts import queue_skills_tuning_round416 as queue


class SkillsTuningTests(unittest.TestCase):
    def test_main_is_selected_profile_and_anchor_keeps_recovery(self):
        module = types.SimpleNamespace(RECIPES=dict(sampling.RECIPES))
        profiles = install(module)
        self.assertEqual(profiles[MAIN], asdict(sampling.RECIPES['ablate_error_types']))
        allowed = {'thought_temperature', 'action_temperature', 'thought_presence', 'action_presence'}
        for role in ['local', '147', '168']:
            changed = {k for k in profiles[MAIN] if profiles[MAIN][k] != profiles[CANDIDATES[role]][k]}
            self.assertTrue(changed)
            self.assertLessEqual(changed, allowed)
        changed = {k for k in profiles[MAIN] if profiles[MAIN][k] != profiles[CANDIDATES['189']][k]}
        self.assertEqual(changed, {'window'})

    def test_healthy_resident_server_is_ready_even_with_requests(self):
        import io
        import json
        responses = [io.BytesIO(json.dumps({'model_path': '/models/Qwen3.5-35B-A3B'}).encode()),
                     io.BytesIO(json.dumps([{'num_reqs': 12, 'num_waiting_reqs': 0}]).encode())]
        with patch.object(queue.OPENER, 'open', side_effect=responses):
            state = queue.model_state('http://resident:18600')
        self.assertTrue(state['ready'])
        self.assertEqual(state['requests'], 12)

    def test_valid_zero_counts_as_finished(self):
        with tempfile.TemporaryDirectory() as d, patch.object(queue, 'RUN', Path(d)):
            block = dict(name='01', seed=333, tasks=['task-a'])
            folder = Path(d) / 'local/01/jobs/skillsbench_policy_s333'
            queue.write(folder / 'manifest.json', dict(rows=[dict(task='task-a', valid=True, reward=0.)]))
            result = queue.result('local', block, 'policy')
            self.assertEqual(result['valid'], 1)
            self.assertEqual(result['mean'], 0.)

    def test_expired_budget_never_starts_new_work(self):
        block = dict(name='01', seed=333, tasks=['a'], policies=['main', 'candidate'],
                     estimated_hours=4.4, gateway_ports=[21600, 21601])
        with tempfile.TemporaryDirectory() as d, patch.object(queue, 'RUN', Path(d)):
            directory = Path(d) / 'local'
            queue.write(directory / 'state.json', dict(started=time.time() - 21 * 3600))
            with patch.object(queue, 'prepare', return_value={'roles': {'local': {'blocks': [block]}}}), \
                 patch.object(queue, 'model_state', return_value={'ready': True, 'requests': 0}), \
                 patch.object(queue.subprocess, 'Popen') as spawn:
                queue.run('local', once=True)
            spawn.assert_not_called()
            self.assertEqual(queue.read(directory / 'status.json')['phase'], 'budget_complete')


if __name__ == '__main__':
    unittest.main()

class QueueAdmissionTests(unittest.TestCase):
    def test_queued_189_ablations_block_even_between_actors(self):
        import socket
        with patch.object(Path, 'glob', return_value=[]), patch.object(queue, 'read', return_value={
                'host': socket.gethostname(), 'pending_ablations': ['skills_remaining']}):
            self.assertIn('queued-node189-ablations', queue.node189_predecessors())

    def test_resident_model_accepts_null_load(self):
        import io,json
        responses=[io.BytesIO(json.dumps({'model_path':'/models/Qwen3.5-35B-A3B'}).encode()),io.BytesIO(b'null')]
        with patch.object(queue.OPENER,'open',side_effect=responses):
            state=queue.model_state('http://resident:18600')
        self.assertTrue(state['ready'])

    def test_reserve_does_not_launch_after_minimum_work_window(self):
        block=dict(name='reserve',seed=666,tasks=['a'],policies=['new-a','new-b'],
            estimated_hours=2.2,gateway_ports=[21900,21901],only_before_minimum_hours=True)
        with tempfile.TemporaryDirectory() as d,patch.object(queue,'RUN',Path(d)):
            queue.write(Path(d)/'local/state.json',dict(started=time.time()-16*3600))
            with patch.object(queue,'prepare',return_value={'roles':{'local':{'blocks':[block]}}}), \
                 patch.object(queue,'model_state',return_value={'ready':True,'requests':0}), \
                 patch.object(queue.subprocess,'Popen') as spawn:
                queue.run('local',once=True)
            spawn.assert_not_called()
            self.assertEqual(queue.read(Path(d)/'local/status.json')['phase'],'budget_complete')

class RemoteOverlapTests(unittest.TestCase):
    def test_only_disjoint_exploration_blocks_overlap_remotely(self):
        blocks=[dict(name=n) for n in ['01_development','02_confirmation','03_seed_replication']]
        registration={'roles':{'147':{'blocks':blocks},'local':{'blocks':blocks}}}
        rows=[dict(complete=False)]*3
        self.assertEqual(queue.runnable_blocks('147',registration,rows,blocks[0]),blocks[:2])
        self.assertEqual(queue.runnable_blocks('local',registration,rows,blocks[0]),blocks[:2])
        self.assertEqual(queue.runnable_blocks('147',registration,rows,blocks[2]),blocks[2:])
