"""Verify candidate controls and that essential followups gate seed repetition."""
from pathlib import Path
import importlib.util,sys,tempfile,time,unittest
from unittest.mock import patch
from power_agent.skills_ablation_round417 import install,MODES
from scripts import queue_skills_tuning_round416 as queue

class FollowupTests(unittest.TestCase):
    def fresh(self):
        spec=importlib.util.spec_from_file_location('_sampling417_test',Path(__file__).parents[1]/'power_agent/progress_sampling_round355.py')
        module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
        install(module);return module

    def test_static_anchor_stays_fixed_even_with_errors_and_repetition(self):
        module=self.fresh();c=module.ProgressController('skills_anchor_static_anchor417')
        for _ in range(3):
            c.observe(True,['false'],'Traceback: RuntimeError: failed')
            for thinking in [True,False]:
                params,_=c.parameters(thinking)
                self.assertEqual(params['temperature'],.8)
                self.assertEqual(params['presence_penalty'],0.)
            self.assertEqual(c.remaining,0)

    def test_single_factor_recipes_preserve_shared_anchor_and_feedback(self):
        module=self.fresh()
        for mode in MODES:
            r=module.RECIPES['skills_anchor_'+mode+'417']
            self.assertEqual((r.thought_temperature,r.action_temperature),(.8,.8))
            self.assertEqual((r.thought_presence,r.action_presence),(0.,0.))
            self.assertEqual(r.feedback_mode,'expanded')
            self.assertEqual(r.window,2)
        self.assertFalse(module.RECIPES['skills_anchor_no_error_trigger417'].errors)
        self.assertTrue(module.RECIPES['skills_anchor_no_error_trigger417'].loops)
        self.assertTrue(module.RECIPES['skills_anchor_no_loop417'].errors)
        self.assertFalse(module.RECIPES['skills_anchor_no_loop417'].loops)

    def test_followups_precede_multiseed_even_after_fifteen_hours(self):
        blocks=[dict(name=name,seed=333,tasks=['a'],policies=['p','q'],estimated_hours=1,gateway_ports=[1,2]) for name in ['01_development','02_confirmation','03_seed_replication']]
        with tempfile.TemporaryDirectory() as tmp,patch.object(queue,'RUN',Path(tmp)):
            queue.write(Path(tmp)/'local/state.json',dict(started=time.time()-16*3600))
            def score(role,block,policy):return dict(policy=policy,valid=int(block['name']!='03_seed_replication'),planned=1)
            with patch.object(queue,'prepare',return_value={'roles':{'local':{'blocks':blocks}}}), \
                patch.object(queue,'result',side_effect=score), \
                patch.object(queue,'model_state',return_value={'ready':True}), \
                patch.object(queue,'post_exploration_ready',return_value=False), \
                patch.object(queue.subprocess,'Popen') as spawn:
                queue.run('local',once=True)
            spawn.assert_not_called()
            self.assertEqual(queue.read(Path(tmp)/'local/status.json')['phase'],'waiting_for_post_exploration_ablations')
