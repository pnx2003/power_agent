from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch,MagicMock
import unittest,socket
from scripts import queue_skills_tuning_round416 as queue

class TailAdmissionTests(unittest.TestCase):
    def reader(self,valid):
        def read(path):
            if path.name=='allow_tail_overlap.json':return dict(enabled=True,max_remaining_tasks=1)
            if path.name=='allocation.json':return dict(jobs=[dict(id='tail',role='node189',priority='ablation',benchmark='skillsbench',tasks=81)])
            if path.name=='manifest.json':return dict(rows=[dict(valid=i<valid) for i in range(81)])
            if path.name=='status.json':return dict(host=socket.gethostname(),active_jobs=[dict(id='tail',pid=42)],pending_ablations=['tail'])
            return {}
        return read

    def test_only_one_tail_is_exempt(self):
        with patch.object(queue,'read',side_effect=self.reader(80)):
            self.assertEqual(queue.node189_tail_overlap(),dict(remaining=1,ignored_pids={42}))
        with patch.object(queue,'read',side_effect=self.reader(79)):
            self.assertIsNone(queue.node189_tail_overlap())

    def test_other_experiments_still_block(self):
        procs=[]
        for pid,script in [(42,'run_main_ablation_round404.py'),(99,'run_paper_baselines_round402.py')]:
            proc=MagicMock();proc.parent.name=str(pid);proc.read_bytes.return_value=('python\0/tmp/'+script+'\0').encode();procs.append(proc)
        with patch.object(queue,'read',side_effect=self.reader(80)),patch.object(Path,'glob',return_value=procs),patch.object(queue,'process_live',return_value=True):
            self.assertEqual(queue.node189_predecessors(),[99])
