"""A repair rerun selects changed decisions and never cherry-picks rewards."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import run_clawarena_affected_round329 as repair
from scripts import run_research_supplement_round326 as campaign

FAILURE='exit=0\n--- stdout ---\n[out#0 @ 0x1] Error initializing the muxer for /tmp/output.wav: Invalid argument\n--- stderr ---\n'


def row(sid,passed):
    return dict(scenario_id=sid,rounds=[dict(passed=passed)],metrics=dict(rounds_passed=int(passed),
        rounds_total=1,task_success_rate=float(passed),tool_permission_score=1.,
        readonly_subagent_score=1.,workspace_permission_score=1.,model_choice_score=1.))


class AffectedTests(unittest.TestCase):
    def test_selects_only_a_changed_recovery_decision_without_using_rewards(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for sid,text,user in [('affected',FAILURE,False),
                                  ('already-detected',FAILURE.replace('exit=0','exit=1'),False),
                                  ('grading-only',FAILURE,True)]:
                path=root/'run'/sid/'work/sessions/main.jsonl'
                path.parent.mkdir(parents=True)
                # Real scenario directories use the s_ prefix.
                path=path.parents[3]/('s_'+sid)/'work/sessions/main.jsonl'
                path.parent.mkdir(parents=True,exist_ok=True)
                turns=[dict(role='assistant',content='Run command.'),
                       dict(role='user' if user else 'tool_result',content=text,reward=0),
                       dict(role='assistant',content='Continue.',reward=1)]
                path.write_text(''.join(json.dumps(t)+'\n' for t in turns))
            self.assertEqual(repair.affected_scenarios(root),{'s_affected':1})

    def merge(self,new):
        directory=tempfile.TemporaryDirectory();root=Path(directory.name)
        (root/'inventory.json').write_text(json.dumps([
            dict(scenario_id='s_a',status='queued',rounds=1),dict(scenario_id='s_b',status='queued',rounds=1)]))
        original=[row('s_a',True),row('s_b',True)]
        calls=[(original,dict(sources={'s_a':'old/a','s_b':'old/b'})),
               (new,dict(sources={'s_a':'new/a'})),([],dict(sources={}))]
        with patch.object(repair,'D',root),patch.object(repair,'ORIGINAL',root/'original'), \
             patch.object(repair,'RESEARCH',root/'research'), \
             patch.object(repair,'collect_scenario_metadata',side_effect=calls):
            result=repair.merge_results({'s_a':1})
        directory.cleanup()
        return result

    def test_new_valid_zero_replaces_old_success(self):
        result=self.merge([row('s_a',False)])
        self.assertEqual(result['passed_rounds'],1)
        self.assertEqual(result['metadata_sources']['s_a'],'new/a')
        self.assertEqual(result['metadata_sources']['s_b'],'old/b')
        self.assertEqual(result['phase'],'finished')

    def test_missing_corrected_result_does_not_fall_back_to_old_success(self):
        result=self.merge([])
        self.assertEqual(result['completed_scenarios'],1)
        self.assertEqual(result['pending_scenarios'],['s_a'])
        self.assertNotIn('s_a',result['metadata_sources'])

    def test_remaining_research_queue_waits_for_correction(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);original=root/'original';original.mkdir()
            (original/'terminal.json').write_text('{}')
            target=root/'correction';target.mkdir()
            (root/'correction_queue_round329.json').write_text(json.dumps(dict(directory=str(target))))
            with patch.object(campaign,'D',root),patch.object(campaign,'CLAW',original):
                self.assertFalse(campaign.predecessor_ready())
                (target/'terminal.json').write_text('{}')
                class Response:
                    def json(self):return dict(active=dict(thought05=0))
                with patch.object(campaign.httpx,'get',return_value=Response()):
                    self.assertTrue(campaign.predecessor_ready())


if __name__=='__main__':unittest.main()
