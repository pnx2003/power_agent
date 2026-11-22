"""Once c19 native lifecycle, real native continuation with synthetic HTTPX."""
import argparse
import asyncio
import copy
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import shlex
import sys
import time
import httpx

ROOT=Path('/cpfs01/pnx/power_agent')
SOURCE=ROOT/'artifacts/prefix128_native_source_round36_20261012'
sys.path[:0]=[str(SOURCE),str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
os.environ['LITELLM_LOCAL_MODEL_COST_MAP']='True'
from power_agent.prefix128_pair_judge_round36 import Prefix128PairJudge,Prefix128SamplingLLM
from scripts.single_tail_fair_budget_support import SingleTailCachedEnvironment
from dotenv import load_dotenv
from loguru import logger
from harbor.models.agent.context import AgentContext
from harbor.models.task.task import Task
from harbor.models.trial.paths import TrialPaths

TRACE='/tmp/round36-prefix128-trace';CHOSEN='/tmp/round36-prefix128-chosen';LOSER='/tmp/round36-prefix128-loser'


class SyntheticHTTPModel(Prefix128SamplingLLM):
    def __init__(self,**kwargs):
        super().__init__(**kwargs);self.generation_requests=[];self.judge_requests=[]
        self.original_fixture_client=self._client
        self._client=httpx.AsyncClient(transport=httpx.MockTransport(self._mock),event_hooks=self._client.event_hooks)
        self.primary_ids=self.tokenizer.encode('Primary discarded reasoning ' * 100).ids[:128]
        self.proposal_ids=self.tokenizer.encode('Proposal selected reasoning ' * 100).ids[:128]
    async def call(self,*args,**kwargs):raise AssertionError('No real model, including publication')
    async def _mock(self,request):
        payload=json.loads(request.content);owner=self._prefix_owner
        if request.url.path.endswith('/v1/chat/completions'):
            self.judge_requests.append(payload)
            assert payload['max_tokens']==64 and payload['temperature']==0
            assert payload['chat_template_kwargs']=={'enable_thinking':False}
            public=json.loads(payload['messages'][1]['content'])
            assert len(public['public_history'])==3 and len(owner._retained.turns)==3
            assert self.generation_requests[3]['input_ids']==self.generation_requests[4]['input_ids']
            container=owner._branches.branch_containers[owner._retained_index]
            before=await owner._command('sudo docker exec '+shlex.quote(container)+' /bin/sh -c '+shlex.quote(
                f'test ! -e {CHOSEN} && test ! -e {LOSER} && cat {TRACE}'))
            assert before.strip()=='PREFIX1\nPREFIX2\nPREFIX3'
            owner.native_selection_barrier=dict(actual_prefix=before.strip(),candidate_tools_executed=0,
                same_prefill=True,public_history_count=3,live_session_identity=id(owner._incumbent_session),
                profile=await owner.inspect(container))
            winner=next(label for label,head in public['actions'].items()if 'Proposal selected reasoning'in head['raw_assistant_prefix'])
            return httpx.Response(200,json=dict(usage=dict(prompt_tokens=200,completion_tokens=11),
                choices=[dict(finish_reason='stop',message=dict(content=json.dumps({'winner':winner})))]))
        assert request.url.path.endswith('/generate')and 'token_ids_logprob'not in payload
        assert payload['sampling_params']['max_new_tokens']>0
        index=len(self.generation_requests);self.generation_requests.append(copy.deepcopy(payload))
        if index<3:
            command=('export ROUND36_EXPORT=preserved; 'if index==0 else'')+f"printf 'PREFIX{index+1}\\n' >> {TRACE}\n"
            complete=False
        elif index in(3,4):
            assert payload['sampling_params']['max_new_tokens']==128
            ids=self.primary_ids if index==3 else self.proposal_ids
            return self._response(ids,False,len(payload['input_ids']))
        elif index==5:
            assert payload['input_ids']==self.generation_requests[3]['input_ids']+self.proposal_ids
            command=f'test "$ROUND36_EXPORT" = preserved && printf "SELECTED\\n" >> {TRACE} && printf selected > {CHOSEN}\n'
            complete=False
        elif index==6:
            command=f'test "$ROUND36_EXPORT" = preserved && test ! -e {LOSER} && test -e {CHOSEN} && printf "round36-tail-confirmed\\n"\n'
            complete=True
        elif index==7:command='';complete=True
        else:raise AssertionError('Unexpected synthetic native generation request')
        content=json.dumps(dict(analysis='Synthetic native lifecycle',plan='Only selected action executes',
            commands=[dict(keystrokes=command,duration=.2)]if command else[],task_complete=complete))
        ids=self.tokenizer.encode('</think>\n'+content+'<|im_end|>').ids
        return self._response(ids,True,len(payload['input_ids']))
    @staticmethod
    def _response(ids,stopped,prompt_count):
        return httpx.Response(200,json=dict(output_ids=ids,meta_info=dict(prompt_tokens=prompt_count,
            completion_tokens=len(ids),cached_tokens=0,output_token_logprobs=[[-.2,t,None]for t in ids],
            finish_reason={'type':'stop'if stopped else'length'})))


class ObservedPrefixActor(Prefix128PairJudge):
    LLM_CLASS=SyntheticHTTPModel
    async def _advance_turn_in_branch(self,turn,session,pending_completion,**kwargs):
        self.native_sessions.append(id(session));return await super()._advance_turn_in_branch(turn,session,pending_completion,**kwargs)
    async def inspect(self,container):
        actual=json.loads(await self._command('sudo docker inspect '+shlex.quote(container)))[0]
        return dict(container=container,resources={k:actual['HostConfig'].get(k)for k in
            ('Memory','MemorySwap','NanoCpus','CpuQuota','CpuPeriod','CpusetCpus','PidsLimit')})


async def main(args):
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for name in('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy'):os.environ.pop(name,None)
    os.environ['OPENAI_API_KEY']='synthetic-no-real-model'
    logger.remove();logger.disable('agentbay')
    paths=TrialPaths(ROOT/'artifacts'/args.name)
    if paths.trial_dir.exists():raise RuntimeError('Preserve original once native canary, no replay')
    paths.mkdir()
    config=json.loads((ROOT/'artifacts/single_tail_q36_configs_round26_20261012/single-tail-training-task_000000_c19dda5b-full_guide-q36-round26-20261012.json').read_text())
    task=Task(Path(config['task']['path']));kwargs=copy.deepcopy(config['agent']['kwargs'])
    for name in('selector_mode','protocol_seconds','scorer_token_reserve','selection_seed'):kwargs.pop(name,None)
    kwargs.update(api_base='http://127.0.0.1:9/v1',experience_index_path=str(SOURCE/'data/compiled_experiences.json'),
        pair_judge_presentation_seed=2026103602,pair_judge_selection_seed=2026103601)
    actor=ObservedPrefixActor(logs_dir=paths.agent_dir,model_name=config['agent']['model_name'],**kwargs)
    await actor._llm.original_fixture_client.aclose();actor.native_sessions=[]
    record=dict(pid=os.getpid(),started_at=datetime.now(timezone.utc).isoformat(),phase='prepared_not_launched',
        passed=False,cleanup_complete=False,source_snapshot=str(SOURCE),task=task.paths.task_dir.name,
        real_model_API_calls=0,hidden_verifier_uploaded_or_executed=False,VM_calls=0,VM_USD=None)
    target=paths.trial_dir/'report.json'
    def save():record['updated_at']=datetime.now(timezone.utc).isoformat();target.write_text(json.dumps(record,indent=2)+'\n')
    save()
    if not args.launch:
        record['phase']='actual_constructor_prepared_zero_VM';await actor._llm._client.aclose();save();return
    envkwargs=copy.deepcopy(config['environment']['kwargs']);envkwargs.update(
        native_image_cache=str(ROOT/'artifacts/tmax_native_training_image_cache_public_base_retry_20261011'),score_before_artifact_collection=False)
    environment=SingleTailCachedEnvironment(environment_dir=task.paths.environment_dir,
        environment_name='round36-prefix128-native',session_id=args.name,trial_paths=paths,
        task_env_config=task.config.environment,**envkwargs)
    started=time.monotonic()
    try:
        record.update(phase='native_starting',VM_calls=1);save();await environment.start(force_build=False)
        record.update(phase='native_ready',native_import_validated=environment.build_report['native_import_validated'],VM_session=environment._session.session_id);save()
        await actor.setup(environment);original=await actor.inspect(environment._container_name)
        context=AgentContext();record['phase']='native_synthetic_actor_running';save();await actor.run(task.instruction,environment,context)
        readback=await environment.exec(f'test ! -e {LOSER} && cat {TRACE} && cat {CHOSEN}',timeout_sec=30)
        assert readback.return_code==0 and readback.stdout.strip()=='PREFIX1\nPREFIX2\nPREFIX3\nSELECTED\nselected'
        prefix=actor._prefix_records[0];model=actor._llm
        assert actor._prefix_consumed and len(actor._prefix_records)==1 and prefix['selected']=='proposal'
        assert len(model.generation_requests)==8 and len(model.judge_requests)==1
        assert len(actor._retained.turns)==6 and len(set(actor.native_sessions))==1 and len(actor.native_sessions)==6
        assert actor._retained.turns[3].seed==prefix['selected_prefix_seed']
        paid=sum(r['completion_tokens']for r in model.prefix_rpc_records)
        assert actor.returned_budget.used==paid and context.n_output_tokens==paid
        assert actor._decode_ledger.incumbent_tokens+actor._decode_ledger.proposal_tokens==paid
        assert actor._retained_state_published and actor._publish_index==6
        assert actor.prototype_record['absolute_sampling_deadline']-actor.prototype_record['protocol_entry_monotonic']==510.
        profiles=actor.prototype_record['matched_child_profiles']
        assert len(profiles)==2 and all(p['actual']['Memory']==2147483648 and p['actual']['NanoCpus']==1000000000 for p in profiles)
        final=await actor.inspect(environment._container_name);assert final['resources']==original['resources']
        record.update(phase='completed',passed=True,retained_native_turns=6,same_live_Tmux_session=True,
            returned_paid_tokens=paid,actual_context_output=context.n_output_tokens,generation_ledger=actor._decode_ledger.summary(),
            prefix_record=prefix,judge_records=actor._pair_judge_records,raw_native_RPC_usage=model.prefix_rpc_records,
            real_HTTPX_mock_requests=9,no_real_model_requests=True,selected_seed_equals_actual_proposal=True,
            recorded_publication_complete=True,candidate_tool_executions=0,marker_readback=readback.stdout,
            actual_selection_barrier=actor.native_selection_barrier,physical_child_profiles=profiles,
            original_profile=original,final_profile=final,
            original_deadline_and_bootstrap_clamp=dict(protocol_entry=actor.prototype_record['protocol_entry_monotonic'],absolute_deadline=actor.prototype_record['absolute_sampling_deadline'],no_reset=True),
            scope='Synthetic HTTPX native controller/VM lifecycle proof only, not task/model quality, random q law or gain');save()
    except BaseException as error:
        record.update(phase='error',error_type=type(error).__name__,error=str(error));save();raise
    finally:
        try:await environment.stop(delete=True);record['cleanup_complete']=True
        except BaseException as error:record['cleanup_error']=type(error).__name__+': '+str(error);raise
        finally:
            await actor._llm._client.aclose();record.update(elapsed_seconds=time.monotonic()-started,ended_at=datetime.now(timezone.utc).isoformat());save()
    print(json.dumps(dict(report=str(target),passed=record['passed'],cleanup=record['cleanup_complete'])))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--name',default='round36_prefix128_native_c19_20261012');parser.add_argument('--launch',action='store_true')
    asyncio.run(main(parser.parse_args()))
