"""Measured I/O with no candidate, plus actual native two-turn publication."""
import os
os.environ['LITELLM_LOCAL_MODEL_COST_MAP']='True'
os.environ.setdefault('OPENAI_API_KEY','offline-no-rpc')
import asyncio
import httpx
import copy
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import tempfile
import time
from types import SimpleNamespace

from harbor.llms.base import LLMResponse
from harbor.models.agent.context import AgentContext
from power_agent.artifact_mcmc_power import RecordedPublicationSession
from power_agent.opus_action_coach_agent import OpusActionCoachAgent as DirectActionReferenceAgent
import power_agent.opus_action_coach_agent as coach_module
from scripts.verify_shared_prefix_late_preaction_round31 import PersistentShell
from scripts.verify_public_oracle_checks_round44 import SOURCE

ROOT=Path('/cpfs01/pnx/power_agent')


async def main():
    old=ROOT/'artifacts/public_oracle_actor_source_round46_20261012'
    manifest=json.loads((old/'driver-manifest.json').read_text())
    config=json.loads(Path(manifest['trials'][0]['configuration']).read_text())
    instruction=(Path(config['task']['path'])/'instruction.md').read_text()
    logs=ROOT/'artifacts/opus_coach_timeout_bound_verification_round54_20261013';logs.mkdir(exist_ok=True)
    template=DirectActionReferenceAgent(logs_dir=logs,model_name=config['agent']['model_name'],**config['agent']['kwargs'])
    assert template._llm.direct_action_mode
    assert template._llm.tokenizer.encode('<|im_start|>assistant\n<think>\n').ids==template._llm.tokenizer.original.encode('<|im_start|>assistant\n<think>\n\n</think>\n\n').ids
    direct_content,direct_reason,direct_status=template._llm._generation_content('{\"commands\":[],\"task_complete\":false}<|im_end|>',True)
    assert direct_status=='complete' and direct_reason is None
    await template._llm._client.aclose();checks=[]
    for arm in ['visible','withheld','timeout']:
        actor=copy.copy(template);actor.coach_arm='visible'if arm=='timeout'else arm;actor.cegis_arm='baseline';actor._coach_consumed=False;actor.coach_records=[];actor._coach_instruction=instruction;actor._aux_responses=[];actor.returned_budget=copy.deepcopy(template.returned_budget);actor._decode_ledger=copy.deepcopy(template._decode_ledger);actor._sample_serial=0;actor._speculative_environment_calls=0
        actor.oracle_records=[];actor._oracle_versions=[];actor._oracle_feedback_tokens=0;actor._oracle_attempts=0
        actor.reference_records=[];actor._reference_consumed=False;actor._actions_without_candidate=0
        actor._sampling_deadline=time.monotonic()+510;actor._event=lambda *args,**kwargs:None
        with tempfile.TemporaryDirectory(prefix='early-reference47-')as temp:
            work=Path(temp);source=work/'oracle.c';source.write_text(SOURCE.replace('PAYLOAD','0x7fc00001u'))
            subprocess.run(['gcc','-O2',str(source),'-o',str(work/'oracle')],check=True,capture_output=True)
            actor.public_oracle=None
            proof=json.loads((ROOT/'artifacts/opus_coach_actual_backend_probe_round51_20261013.json').read_text())
            async def mock_coach(payload,**kwargs):
                assert payload['original_task']==instruction and 'DONE'in payload['observed_terminal_output']
                if arm=='timeout':raise httpx.ReadTimeout('Recorded real R51 failure class')
                return dict(proof)
            coach_module.request_opus_plan=mock_coach
            class Environment:
                session_id='actual-reference-without-candidate'
                async def exec(self,command,**kwargs):
                    outcome=subprocess.run(['bash','-c',command],cwd=work,capture_output=True,text=True,timeout=15)
                    return SimpleNamespace(return_code=outcome.returncode,stdout=outcome.stdout,stderr=outcome.stderr)
            session=SimpleNamespace(environment=Environment());actor._environment=SimpleNamespace(default_user='root')
            actor._incumbent_session=session;shell=PersistentShell()
            def response():
                content=json.dumps(dict(analysis='First ordinary action',plan='Inspect public binary next',commands=[dict(keystrokes='printf DONE\n',duration=.1)],task_complete=False))
                ids=actor._llm.tokenizer.encode(content).ids
                return LLMResponse(content=content,completion_token_ids=ids,
                    extra=dict(generation_status='complete',dual_logprobs=dict(base_logprobs=[-.2]*len(ids),proposal_logprobs=[-.2]*len(ids)),target_logprobs=[-.2]*len(ids)))
            class Chat:
                _interleaved_thinking=True
                total_input_tokens=0;total_output_tokens=0;total_cache_tokens=0;total_cost=0.
                def __init__(self):self._messages=[];self.details=[]
                def _accumulate_rollout_details(self,response):self.details.append(response)
            try:
                async def execute(commands,session):return False,shell.execute(commands)
                actor._execute_turn_commands=execute
                raw=response();turn=actor._turn_from_response(raw,'Public task',7)
                observation,pending,terminal=await actor._advance_turn_in_branch(turn,session,False)
                assert not (work/'candidate').exists()
                record=actor.coach_records[0]
                debit=actor.coach_max_tokens if arm=='timeout'else proof['output_tokens']
                assert actor.returned_budget.used==debit
                assert actor._decode_ledger.proposal_tokens==debit
                if arm=='timeout':
                    assert record['returned_usage_unknown'] and not record['feedback_visible']
                    assert record['possible_teacher_output_interval']==[0,actor.coach_max_tokens]
                    assert 'output_tokens_charged'not in record and not actor._aux_responses
                else:
                    assert record['status']=='returned',record
                    assert actor._aux_responses[0].usage.completion_tokens==debit
                assert ('Opus 5.5 next-step suggestion'in observation)==(arm=='visible')
                assert not pending and not terminal and not turn.complete
                assert actor._coach_consumed and len(actor.coach_records)==1
                await actor._advance_turn_in_branch(turn,session,False,record_transition=False)
                assert actor.returned_budget.used==debit
                second=actor._turn_from_response(response(),observation,8);second.terminal_output='Recorded follow-up'
                actor._context=AgentContext(metadata={});actor._session=RecordedPublicationSession()
                actor._publishing=True;actor._publish_index=0;actor._pending_completion=False
                actor._trajectory_steps=[];actor._max_episodes=2;actor._enable_summarize=False
                async def recorded_sample(root_prompt,chat):
                    turn.input_prompt=root_prompt;return SimpleNamespace(turns=[turn,second])
                actor._sample_cumulative=recorded_sample
                await actor._run_agent_loop('Public task',Chat(),instruction)
                assert actor._publish_index==2 and actor._trajectory_steps[0].observation.results[0].content==observation
                checks.append(dict(arm=arm,passed=True,actual_native_two_turn_publication=True,
                    mocked_teacher_response_from_separate_actual_ABI_proof=True,
                    teacher_budget_debited_once=debit,teacher_usage_exactly_known=(arm!='timeout'),reasoning_not_double_charged=True,
                    plan_visible=(arm=='visible')))
            finally:shell.close()
    result=dict(at=datetime.now(timezone.utc).isoformat(),passed=True,scenarios=checks,actor_API_calls=0,VM_calls=0,
        full_task_win_or_method_gain_proven=False,scope='Mocked paid-teacher receipt integration and actual native publication; real teacher API separately verified.')
    (ROOT/'artifacts/opus_coach_timeout_bound_verification_round54_20261013.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':asyncio.run(main())
