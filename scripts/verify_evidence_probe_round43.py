"""Actual constructor and controller hooks, physical local shell, mocked paid RPC."""
import os
os.environ['LITELLM_LOCAL_MODEL_COST_MAP']='True'
os.environ.setdefault('OPENAI_API_KEY','offline-no-rpc')
import asyncio
import copy
from datetime import datetime,timezone
import json
from pathlib import Path
import shlex
import subprocess
import tempfile
import time
from types import SimpleNamespace

import httpx
from harbor.llms.base import LLMResponse
from harbor.agents.terminus_2.terminus_2 import Terminus2
from harbor.models.agent.context import AgentContext
from power_agent.artifact_mcmc_power import RecordedPublicationSession
from power_agent.evidence_probe_agent import EvidenceProbeAgent
from power_agent.diagnostic_experience_power import ReturnedTokenBudget
from power_agent.sampling_cost import DecodeLedger
from scripts.verify_shared_prefix_late_preaction_round31 import PersistentShell

ROOT=Path('/cpfs01/pnx/power_agent')
SOURCE=ROOT/'artifacts/evidence_probe_actor_source_round43_20261012'


async def main():
    manifest=json.loads((SOURCE/'driver-manifest.json').read_text())
    config=json.loads(Path(manifest['trials'][0]['configuration']).read_text())
    log=ROOT/'artifacts/evidence_probe_hook_verification_round43_20261012';log.mkdir(exist_ok=True)
    actor_template=EvidenceProbeAgent(logs_dir=log,model_name=config['agent']['model_name'],**config['agent']['kwargs'])
    assert actor_template._mcmc_steps==0 and actor_template.returned_budget.limit==8192
    assert actor_template._protocol_seconds==510 and actor_template._sampling_boundary_reserve_sec==90
    await actor_template._llm._client.aclose()
    checks=[]
    for scenario,arm in [('supported','targeted'),('supported','withheld'),('supported','baseline'),
        ('unexpected_exit','targeted'),('ambiguous','targeted'),('unknown_API_usage','targeted')]:
        actor=copy.copy(actor_template);events=[]
        actor.probe_arm=arm;actor._probe_consumed=False;actor.probe_records=[]
        actor.returned_budget=ReturnedTokenBudget(8192);actor._decode_ledger=DecodeLedger(proposal_token_limit=32768)
        actor._sampling_deadline=time.monotonic()+510;deadline=actor._sampling_deadline
        actor._proposal_spent_sec=0.;actor._aux_responses=[]
        actor._sample_serial=0;actor._speculative_environment_calls=0
        actor._llm=copy.copy(actor_template._llm)
        actor._event=lambda event,**values:events.append(dict(event=event,**values))
        actor._task_instruction='Preserve the existing shell export and execute the evidence-supported action.'
        with tempfile.TemporaryDirectory(prefix='evidence-probe-hook-')as temp:
            work=Path(temp);trace=work/'trace';(work/'evidence').write_text('present')
            primary=f"printf 'PRIMARY:%s\\n' \"$PROBE_EXPORT\" >> {shlex.quote(str(trace))}\n"
            alternative=f"printf 'ALTERNATIVE:%s\\n' \"$PROBE_EXPORT\" >> {shlex.quote(str(trace))}\n"
            content=json.dumps(dict(analysis='Check whether evidence exists before selecting the branch.',plan='One action',
                commands=[dict(keystrokes=primary,duration=.1)],task_complete=False))
            ids=actor._llm.tokenizer.encode(content).ids
            raw=LLMResponse(content=content,reasoning_content='Check whether evidence is present.',
                completion_token_ids=ids,usage=SimpleNamespace(completion_tokens=len(ids)),
                extra=dict(generation_status='complete',dual_logprobs=dict(base_logprobs=[-.2]*len(ids),proposal_logprobs=[-.2]*len(ids)),target_logprobs=[-.2]*len(ids)))
            proposal=dict(use_probe=True,h0='evidence absent',h1='evidence present',
                probe_cmd='if test -f evidence; then printf STATE1; else printf STATE0; fi',
                pattern0='STATE0',pattern1='STATE1',exit_ok=[0],alt_cmds=[alternative])
            if scenario=='unexpected_exit':proposal['probe_cmd']='a_command_that_does_not_exist | cat'
            if scenario=='ambiguous':proposal['pattern0']='STATE0|STATE1'
            requests=[];queries=[]
            def transport(request):
                requests.append(json.loads(request.content))
                assert not trace.exists()
                assert requests[-1]['max_tokens']==512
                if scenario=='unknown_API_usage':raise httpx.ReadTimeout('Fixture lost response',request=request)
                return httpx.Response(200,json=dict(usage=dict(prompt_tokens=100,completion_tokens=41,prompt_tokens_details={'cached_tokens':0}),
                    choices=[dict(finish_reason='stop',message=dict(content=json.dumps(proposal)))]))
            actor._llm._client=httpx.AsyncClient(transport=httpx.MockTransport(transport))
            class Environment:
                session_id='offline-real-persistent-shell'
                async def exec(self,command,**kwargs):
                    queries.append(command)
                    outcome=subprocess.run(['bash','-c',command],cwd=work,capture_output=True,text=True,timeout=5)
                    return SimpleNamespace(return_code=outcome.returncode,stdout=outcome.stdout,stderr=outcome.stderr)
            environment=Environment();actor._environment=SimpleNamespace(default_user='root')
            session=SimpleNamespace(environment=environment);actor._incumbent_session=session
            async def cwd(environment):return str(work)
            actor._cwd=cwd
            prior=SimpleNamespace(commands=[],terminal_output='Existing public feedback')
            state=SimpleNamespace(turns=[prior],partial=None)
            actor.returned_budget.charge(len(ids));actor._decode_ledger.charge(len(ids),True)
            shell=PersistentShell()
            try:
                shell.execute([SimpleNamespace(keystrokes="export PROBE_EXPORT='preserved'\n")])
                pid=shell.process.pid
                response=await actor._select_action_response(state,None,'Actual existing public feedback',raw,False)
                assert response is raw and response.completion_token_ids==ids
                parsed=actor._parse(response)
                expect_alternative=arm=='targeted' and scenario=='supported'
                assert parsed[0][0].keystrokes==(alternative if expect_alternative else primary)
                class Chat:
                    _interleaved_thinking=True
                    total_input_tokens=0
                    total_output_tokens=0
                    total_cache_tokens=0
                    total_cost=0.
                    def __init__(self):self._messages=[];self.details=[]
                    def _accumulate_rollout_details(self,response):self.details.append(response)
                chat=Chat();actor._commit_planned_response(chat,'Public input',response)
                assert ('ALTERNATIVE' in chat._messages[-1]['content'])==expect_alternative
                turn=actor._turn_from_response(response,'Public input',7)
                async def execute(commands,session):return False,shell.execute(commands)
                actor._execute_turn_commands=execute
                observation,_,_=await actor._advance_turn_in_branch(turn,session,False)
                assert trace.read_text()==('ALTERNATIVE' if expect_alternative else 'PRIMARY')+':preserved\n'
                assert shell.process.pid==pid and actor._sampling_deadline==deadline
                probe_visible=arm=='targeted' and scenario!='unknown_API_usage'
                assert ('Real diagnostic performed BEFORE' in observation)==probe_visible
                paid=0 if arm=='baseline' else 512 if scenario=='unknown_API_usage' else 41
                assert actor.returned_budget.used==len(ids)+paid
                assert len(requests)==int(arm!='baseline')
                # Exercise the actual publisher and its next-prompt guard. The
                # prior test only checked the sampling hooks and missed two
                # different feedback renderings at publication time.
                content2=json.dumps(dict(analysis='Recorded continuation',plan='Finish the record',commands=[],task_complete=False))
                ids2=actor._llm.tokenizer.encode(content2).ids
                raw2=LLMResponse(content=content2,completion_token_ids=ids2,
                    extra=dict(generation_status='complete',dual_logprobs=dict(base_logprobs=[-.2]*len(ids2),proposal_logprobs=[-.2]*len(ids2)),target_logprobs=[-.2]*len(ids2)))
                next_turn=actor._turn_from_response(raw2,observation,8)
                next_turn.terminal_output='Recorded continuation output'
                actor._context=AgentContext(metadata={})
                actor._session=RecordedPublicationSession()
                actor._selected_state=SimpleNamespace(turns=[turn,next_turn])
                actor._publishing=True;actor._publish_index=0
                actor._pending_completion=False;actor._trajectory_steps=[]
                actor._max_episodes=2;actor._enable_summarize=False
                publication_chat=Chat()
                await Terminus2._run_agent_loop(actor,'Public input',publication_chat,'')
                assert actor._publish_index==2
                assert actor._trajectory_steps[0].observation.results[0].content==observation
                actor._publishing=False
                checks.append(dict(scenario=scenario,arm=arm,passed=True,alternative_selected=expect_alternative,
                    paid_auxiliary_tokens=paid,probe_calls=len(queries),probe_visible=probe_visible,
                    original_physical_token_ids_retained=True,actual_history_contains_selected_action=True,
                    same_persistent_shell_export=True,absolute_deadline_unchanged=True,
                    actual_Terminus_publication_loop_two_turns=True,publication_observation_equals_sampling=True))
            finally:
                shell.close();await actor._llm._client.aclose()
    result=dict(at=datetime.now(timezone.utc).isoformat(),passed=all(r['passed']for r in checks),
        scenarios=checks,model_API_calls=0,VM_calls=0,actual_generated_model_probabilities_tested=False,
        frozen_import_source=__import__(EvidenceProbeAgent.__module__,fromlist=['']).__file__,
        scope='Actual native constructor/parser/commit/turn/observation hooks with mocked RPC and real persistent local shell; no new live-environment transport or task quality proof.')
    (ROOT/'artifacts/evidence_probe_hook_verification_round43_20261012.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':asyncio.run(main())
