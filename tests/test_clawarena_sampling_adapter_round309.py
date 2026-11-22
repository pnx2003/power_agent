"""Regression checks for ClawArena feedback and token-level stage transitions."""
import ast
import asyncio
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from power_agent.clawarena_feedback_signal_round309 import tool_error
ROOT=Path('/cpfs01/pnx/power_agent')

def fresh(role, content):
    return [{'role':'assistant','content':'previous reply'}, {'role':role,'content':content}]

class FeedbackTests(unittest.TestCase):
    def test_official_failure_formats(self):
        failures=['[subagent error] agent x exceeded token limit 100000 (cur=101760)',
                  'RunSubagent error: unknown subagent', "forbidden: path '/x' is outside this agent's accessible scope.",
                  'tool error: file must be read before overwrite.', 'file not found: /x',
                  'exit=1\n--- stdout ---\n\n--- stderr ---\n', 'bash timeout after 120000ms',
                  '[TRUNCATED] max_iterations reached without final answer',
                  'TypeError: test failure']
        for text in failures:
            with self.subTest(text=text):self.assertTrue(tool_error(fresh('tool',text)))
    def test_user_notification(self):
        self.assertTrue(tool_error(fresh('user','<task-notification>Background subagent FAILED.\nerror: timeout</task-notification>')))
        self.assertTrue(tool_error(fresh('user','<task-notification>Background bash command completed.\nexit=2\n</task-notification>')))
    def test_recovery_does_not_repeat(self):
        messages=fresh('tool','TypeError: old failure')
        messages.extend([{'role':'assistant','content':'recovery reply'},{'role':'tool','content':'exit=0\nOK'}])
        self.assertFalse(tool_error(messages))
    def test_success_and_question_are_not_failures(self):
        for role,text in [('tool','exit=0\nOK'),('tool','wrote 100 chars to /x'),
                         ('user','Please explain TypeError: and forbidden: messages.'),
                         ('user',"Hmm, the previous answer didn't quite land. Missing file.")]:
            self.assertFalse(tool_error(fresh(role,text)))
    def test_nested_tool_result(self):
        self.assertTrue(tool_error(fresh('tool',json.dumps({'stderr':'TypeError: failed'}))))

class StageTests(unittest.IsolatedAsyncioTestCase):
    async def test_native_stage_boundaries(self):
        from scripts import clawarena_paired_proxy_round307 as g
        source=ROOT/'power_agent/hybrid_length_feedback_round295.py'
        tree=ast.parse(source.read_text());fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='stage_parameters')
        scope={'BOUNDARY':8192};exec(compile(ast.Module(body=[fn],type_ignores=[]),str(source),'exec'),scope)
        for recovery in (False,True):
            for thinking in (False,True):
                for count in (0,8191,8192,9000):
                    self.assertEqual(g.stage_parameters('hybrid_thought05',recovery,thinking,count),scope['stage_parameters']('hybrid_thought05',recovery,thinking,count))
        token=g.TOKENIZER.encode('a',add_special_tokens=False)[0]
        for recovery in (False,True):
            calls=[]
            async def fake_physical(client,path,payload,audit):
                calls.append((payload,audit))
                phase=audit['phase']
                if phase=='short_thought':ids=[token]*8192;reason='length'
                elif phase in ('long_thought','recovery_thought'):ids=[g.THINK_END];reason='stop'
                else:ids=[g.EOS[0]];reason='stop'
                return {'meta_info':{'output_token_logprobs':[[0.,i,None] for i in ids],
                     'prompt_tokens':len(payload['input_ids']),'completion_tokens':len(ids),'finish_reason':{'type':reason}}}
            messages=[{'role':'user','content':'Continue.'}]
            if recovery:messages=[{'role':'user','content':'Run the command.'}]+fresh('tool','TypeError: failed')
            with patch.object(g,'physical',fake_physical),patch.object(g,'emit'):
                await g.manager(None,dict(messages=messages,max_completion_tokens=9000),'thought05',{})
            names=[audit['phase'] for payload,audit in calls]
            self.assertEqual(names,['recovery_thought','action'] if recovery else ['short_thought','long_thought','action'])
            if not recovery:
                self.assertEqual(calls[0][0]['sampling_params']['max_new_tokens'],8192)
                long=calls[1][0]['sampling_params'];self.assertEqual((long['temperature'],long['top_p'],long['top_k']),(1.,1.,-1))
                self.assertEqual(calls[1][0]['input_ids'][-8192:],[token]*8192)
            else:
                self.assertEqual(calls[0][0]['sampling_params']['presence_penalty'],.5)
                self.assertEqual(calls[0][0]['sampling_params']['max_new_tokens'],9000)
            self.assertEqual(calls[-1][0]['sampling_params']['temperature'],.6)

if __name__=='__main__':unittest.main()
