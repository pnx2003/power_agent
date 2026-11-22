"""Controls must preserve the reference method, native stopping, and fair accounting."""
import unittest
from pathlib import Path
import tempfile
from unittest.mock import patch

from power_agent.research_sampling_round326 import POLICIES, recovery_for
from scripts import clawarena_paired_proxy_round307 as core
from scripts.summarize_research_supplement_round326 import paired_interval, score
from scripts.run_research_supplement_round326 import subset, claw_job


class DecodingTests(unittest.IsolatedAsyncioTestCase):
    async def reply(self,policy=None,error=False,long=False,early_eos=False):
        calls=[]
        class Tokenizer:
            def apply_chat_template(self,*args,**kwargs):return [42]*100
            def decode(self,*args,**kwargs):return 'done'
        class Parser:
            def __init__(self,**kwargs):pass
            def parse_non_stream(self,text):return '',text
        async def physical(client,path,payload,audit):
            p=payload['sampling_params']
            calls.append(p)
            if early_eos:ids=[43,core.EOS[0]]
            elif audit['phase'] in ('fixed','fixed_base'):
                ids=[43,core.THINK_END,44,core.EOS[0]]
            elif core.THINK_END not in payload['input_ids']:
                ids=[43]*8192 if long and len(calls)==1 else [43,core.THINK_END]
            else:ids=[44,core.EOS[0]]
            return dict(meta_info=dict(prompt_tokens=len(payload['input_ids']),completion_tokens=len(ids),
                cached_tokens=80,output_token_logprobs=[[0,t,None] for t in ids],
                finish_reason=dict(type='length' if len(ids)==8192 else 'stop')))
        audit=dict(sampling_policy=policy,random_draw=.9,native_seed=123) if policy else {}
        with patch.object(core,'TOKENIZER',Tokenizer()),patch.object(core,'ReasoningParser',Parser), \
             patch.object(core,'physical',physical),patch.object(core,'emit'), \
             patch.object(core,'tool_error',return_value=['public error'] if error else []):
            result=await core.manager(None,dict(messages=[dict(role='user',content='Continue.')],
                max_completion_tokens=9000),'thought05',audit)
        return calls,result

    async def test_registered_method_preserves_existing_decoding_for_both_triggers(self):
        for error,long in [(False,False),(True,False),(False,True)]:
            old,result_old=await self.reply(error=error,long=long)
            new,result_new=await self.reply('method',error=error,long=long)
            self.assertEqual([{k:v for k,v in p.items() if k!='sampling_seed'} for p in new],old)
            self.assertEqual(result_old['usage'],result_new['usage'])

    async def test_native_seed_field_and_physical_continuation_accounting(self):
        from sglang.srt.sampling.sampling_params import SamplingParams
        calls,result=await self.reply('method',error=True)
        for i,p in enumerate(calls):
            self.assertEqual(p['sampling_seed'],123+i)
            self.assertEqual(SamplingParams(**p).sampling_seed,123+i)
        self.assertEqual(result['usage']['prompt_tokens'],100)
        self.assertEqual(result['usage']['completion_tokens'],4)
        self.assertEqual(calls[-1]['temperature'],.6)
        self.assertEqual(calls[-1]['presence_penalty'],0.)

    async def test_full_reply_control_changes_action_but_not_recovery_thought(self):
        method,_=await self.reply('method',error=True)
        full,_=await self.reply('full_reply_recovery',error=True)
        self.assertEqual(method[0],full[0])
        self.assertEqual(full[-1]['temperature'],1.)
        self.assertEqual(full[-1]['presence_penalty'],.5)

    async def test_fixed_controls_are_single_request_and_ignore_failure(self):
        for name in ('fixed_base','fixed_general','fixed_explore'):
            calls,_=await self.reply(name,error=True)
            self.assertEqual(len(calls),1)
            self.assertNotIn(core.THINK_END,calls[0]['stop_token_ids'])

    async def test_early_eos_does_not_force_thought_or_generate_another_candidate(self):
        for name in POLICIES:
            calls,_=await self.reply(name,early_eos=True)
            self.assertEqual(len(calls),1)

    async def test_length_and_feedback_controls_have_distinct_interventions(self):
        calls,_=await self.reply('length_only',error=True)
        self.assertEqual(calls[0]['temperature'],.6)
        calls,_=await self.reply('recovery_only')
        self.assertEqual(calls[0]['max_new_tokens'],9000)
        calls,_=await self.reply('temperature_only',error=True)
        self.assertEqual(calls[0]['temperature'],1.)
        self.assertEqual(calls[0]['presence_penalty'],0.)


class DesignTests(unittest.TestCase):
    def test_completed_scenario_is_preserved_on_resume_including_zero(self):
        metadata=[dict(scenario_id='completed-zero')]
        with tempfile.TemporaryDirectory() as directory, \
             patch('clawarena_team.scoring.report.collect_scenario_metadata',return_value=(metadata,{})), \
             patch('clawarena_team.scoring.report.build_run_report',return_value=({'score':0.},'zero retained')), \
             patch('scripts.run_research_supplement_round326.subprocess.Popen') as launch:
            result=claw_job(Path(directory),dict(tasks=['completed-zero'],id='resume'),{}, {})
        self.assertEqual(result['phase'],'finished')
        launch.assert_not_called()

    def test_random_trigger_is_independent_of_public_error(self):
        for draw in (.01,.99):
            self.assertEqual(recovery_for(POLICIES['random_trigger'],[],draw),
                             recovery_for(POLICIES['random_trigger'],['error'],draw))
        self.assertFalse(recovery_for(POLICIES['length_only'],['error'],.01))

    def test_subset_is_stable_unique_and_independent_of_input_order(self):
        names=[f'task{i:03d}' for i in range(81)]
        self.assertEqual(subset(names,24),subset(list(reversed(names)),24))
        self.assertEqual(len(set(subset(names,24))),24)

    def test_sms_uses_round_weighted_success_before_management_product(self):
        self.assertAlmostEqual(score([(1,1,0.),(0,9,1.)],'clawarena'),.05)

    def test_bootstrap_clusters_tasks_and_keeps_seeds_together(self):
        left={111:{'a':(1.,),'b':(0.,)},222:{'a':(1.,),'b':(0.,)}}
        right={111:{'a':(0.,),'b':(0.,)},222:{'a':(0.,),'b':(0.,)}}
        result=paired_interval(left,right,'skillsbench',draws=100)
        self.assertEqual(result['paired_units'],2)
        self.assertEqual(result['paired_seeds'],[111,222])
        self.assertEqual(result['delta'],.5)
        self.assertEqual(result['ci95'],[0.,1.])


if __name__=='__main__':unittest.main()
