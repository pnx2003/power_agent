"""Regress observed unlabelled worker costs and masked FFmpeg failures."""
import json
from pathlib import Path
import tempfile
import unittest

from power_agent.clawarena_costs_round328 import physical_costs
from power_agent.clawarena_feedback_round328 import tool_error as candidate
from power_agent.clawarena_feedback_signal_round309 import tool_error as original
from scripts.summarize_research_supplement_round326 import diagnostics


FAILURE='exit=0\n--- stdout ---\n[out#0 @ 0x1] Error initializing the muxer for /tmp/target.wav: Invalid argument\n--- stderr ---\n'


class FeedbackTests(unittest.TestCase):
    def test_masked_ffmpeg_failure_is_detected_inside_bash_result(self):
        messages=[dict(role='tool',content=FAILURE)]
        self.assertFalse(original(messages))
        self.assertTrue(candidate(messages))

    def test_file_read_and_user_question_do_not_become_failures(self):
        for message in [dict(role='user',content=FAILURE),
                        dict(role='tool',content='1\t'+FAILURE.replace('\n','\n2\t')),
                        dict(role='tool',content='Error initializing the muxer is an example in the documentation.')]:
            self.assertFalse(candidate([message]))

    def test_candidate_preserves_one_reply_window(self):
        messages=[dict(role='tool',content=FAILURE),dict(role='assistant',content='Retrying.'),
                  dict(role='tool',content='exit=0\n--- stdout ---\nDone.\n--- stderr ---\n')]
        self.assertFalse(candidate(messages))

    def test_background_bash_error_can_be_detected_without_grading_feedback(self):
        message=dict(role='user',content='<task-notification>Background bash command completed.\n'+FAILURE+'</task-notification>')
        self.assertTrue(candidate([message]))
        self.assertFalse(candidate([dict(role='user',content='Previous answer failed the evaluator.')]))


class CostTests(unittest.TestCase):
    def test_worker_without_scenario_is_included_in_physical_cost(self):
        rows=[dict(scenario='task',role='main',status=200,endpoint='http://model/generate',seconds=1.,
                   usage=dict(prompt_tokens=100,completion_tokens=10)),
              dict(scenario=None,role='pool',status=200,endpoint='http://model/v1/chat/completions',seconds=2.,
                   usage=dict(prompt_tokens=200,completion_tokens=20))]
        result=physical_costs(rows)
        self.assertEqual((result['requests'],result['input_tokens'],result['output_tokens']),(2,300,30))
        self.assertEqual(result['unattributed_requests'],1)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)
            (path/'physical_calls.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            published=diagnostics(path,{'task'})['physical_costs']
        self.assertEqual(published['requests'],2)
        self.assertEqual(published['input_tokens'],300)


if __name__=='__main__':unittest.main()
