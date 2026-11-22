"""Actual public executable, native turn/confirmation/publication integration."""
import os
os.environ['LITELLM_LOCAL_MODEL_COST_MAP']='True'
os.environ.setdefault('OPENAI_API_KEY','offline-no-rpc')
import asyncio
import copy
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import tempfile
import time
from types import SimpleNamespace

from harbor.llms.base import LLMResponse
from harbor.agents.terminus_2.terminus_2 import Terminus2
from harbor.models.agent.context import AgentContext
from power_agent.artifact_mcmc_power import RecordedPublicationSession
from power_agent.public_oracle_recovery_agent import PublicOracleRecoveryAgent
from power_agent.public_oracle_recovery_agent import EARLY_CANDIDATE_PROTOCOL
from scripts.verify_shared_prefix_late_preaction_round31 import PersistentShell
from scripts.verify_public_oracle_checks_round44 import SOURCE

ROOT=Path('/cpfs01/pnx/power_agent')


async def main():
    old=ROOT/'artifacts/evidence_probe_actor_source_round43_20261012'
    manifest=json.loads((old/'driver-manifest.json').read_text())
    config=json.loads(Path(manifest['trials'][0]['configuration']).read_text())
    instruction=(Path(config['task']['path'])/'instruction.md').read_text()
    logs=ROOT/'artifacts/public_oracle_hook_verification_round45_20261012';logs.mkdir(exist_ok=True)
    template=PublicOracleRecoveryAgent(logs_dir=logs,model_name=config['agent']['model_name'],**config['agent']['kwargs'])
    await template._llm._client.aclose()
    checks=[]
    for arm in ['feedback','withheld','baseline']:
        actor=copy.copy(template);actor.cegis_arm=arm
        actor.early_candidate_protocol=arm!='baseline'
        actor.oracle_records=[];actor._oracle_versions=[];actor._oracle_feedback_tokens=0;actor._oracle_attempts=0
        actor._sampling_deadline=time.monotonic()+510;actor._sample_serial=0;actor._speculative_environment_calls=0
        events=[];actor._event=lambda event,**values:events.append(dict(event=event,**values))
        with tempfile.TemporaryDirectory(prefix='oracle-native45-')as temp:
            work=Path(temp)
            for name,payload in [('oracle','0x7fc00001u'),('candidate','0x7fc00000u')]:
                source=work/(name+'.c');source.write_text(SOURCE.replace('PAYLOAD',payload))
                subprocess.run(['gcc','-O2',str(source),'-o',str(work/name)],check=True,capture_output=True)
            actor.public_oracle=dict(mode='binary_i32_f32',oracle_argv=[str(work/'oracle')],
                candidate_argv=[str(work/'candidate')],candidate_path=str(work/'candidate'),source_paths=[str(work/'candidate.c')])
            class Environment:
                session_id='actual-local-public-check'
                async def exec(self,command,**kwargs):
                    outcome=subprocess.run(['bash','-c',command],cwd=work,capture_output=True,text=True,timeout=15)
                    return SimpleNamespace(return_code=outcome.returncode,stdout=outcome.stdout,stderr=outcome.stderr)
            session=SimpleNamespace(environment=Environment());actor._environment=SimpleNamespace(default_user='root')
            actor._incumbent_session=session
            shell=PersistentShell()
            def response(complete):
                content=json.dumps(dict(analysis='Candidate built',plan='Finish',commands=[dict(keystrokes='printf DONE\n',duration=.1)],task_complete=complete))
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
                raw=response(True);turn=actor._turn_from_response(raw,'Public task',7)
                observation,pending,terminal=await actor._advance_turn_in_branch(turn,session,False)
                visible=arm=='feedback'
                assert ('actual mismatch' in observation)==visible
                assert turn.complete is not visible and pending is not visible and not terminal
                assert actor._parse(turn.response)[1] is not visible
                if arm!='baseline':
                    assert actor.oracle_records[0]['status']=='violation'
                    assert actor.oracle_records[0]['examples'][0]['input_int32']==-104729
                assert actor._oracle_feedback_tokens<=200
                second=actor._turn_from_response(response(False),observation,8)
                second.terminal_output='Recorded follow-up'
                actor._context=AgentContext(metadata={});actor._session=RecordedPublicationSession()
                actor._selected_state=SimpleNamespace(turns=[turn,second]);actor._publishing=True
                actor._publish_index=0;actor._pending_completion=False;actor._trajectory_steps=[]
                actor._max_episodes=2;actor._enable_summarize=False
                actor.early_candidate_protocol=True
                async def recorded_sample(root_prompt,chat):
                    assert EARLY_CANDIDATE_PROTOCOL in root_prompt
                    assert actor._task_instruction==instruction
                    turn.input_prompt=root_prompt
                    return SimpleNamespace(turns=[turn,second])
                actor._sample_cumulative=recorded_sample
                await actor._run_agent_loop('Public task',Chat(),instruction)
                assert actor._publish_index==2
                assert actor._trajectory_steps[0].observation.results[0].content==observation
                assert raw.completion_token_ids==turn.response.completion_token_ids
                actor._publishing=False
                # The unchanged candidate does not consume another test version.
                if arm!='baseline':
                    again=await actor._public_check(session)
                    assert again['status']=='same_version'
                checks.append(dict(arm=arm,passed=True,real_public_executable_check=arm!='baseline',
                    completion_rescinded=visible,withheld_result_absent_from_policy=arm=='withheld',
                    actual_native_two_turn_publication=True,shared_early_protocol_sampling_and_publication=True,
                    original_guide_instruction_preserved=True,feedback_tokens=actor._oracle_feedback_tokens))
            finally:shell.close()
    result=dict(at=datetime.now(timezone.utc).isoformat(),passed=True,scenarios=checks,actor_API_calls=0,VM_calls=0,
        scope='Actual compiled counterexample and native parsing, confirmation, next prompt and recorded publication. No model repair or benchmark gain proof.')
    (ROOT/'artifacts/public_oracle_hook_verification_round45_20261012.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':asyncio.run(main())
