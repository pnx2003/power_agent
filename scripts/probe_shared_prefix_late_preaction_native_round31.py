"""One original c19 cached VM, synthetic complete responses and local scorer."""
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

ROOT=Path('/cpfs01/pnx/power_agent')
SOURCE=ROOT/'artifacts/shared_prefix_late_preaction_source_fixedclock_v2_round31_20261012'
sys.path[:0]=[str(SOURCE),str(ROOT),'/cpfs01/pnx/terminal-bench-2-1']
os.environ['LITELLM_LOCAL_MODEL_COST_MAP']='True'
from power_agent.shared_prefix_late_preaction_mh import SharedPrefixLatePreActionMH,LocalActionPotentials
from power_agent.experience_sampling_ablation import SamplingComputeLLM
from scripts.single_tail_fair_budget_support import SingleTailCachedEnvironment
from scripts.tmax_fourth_preaction_public_renderer_round31 import sections
from dotenv import load_dotenv
from loguru import logger
from harbor.llms.base import LLMResponse
from harbor.models.agent.context import AgentContext
from harbor.models.metric import UsageInfo
from harbor.models.task.task import Task
from harbor.models.trial.paths import TrialPaths

TRACE='/tmp/round31-native-prefix-trace'
CHOSEN='/tmp/round31-native-chosen'
LOSER='/tmp/round31-native-unselected'


class SyntheticLocalModel(SamplingComputeLLM):
    def __init__(self,**kwargs):
        super().__init__(**kwargs);self.calls=[];self.endpoint_requests=0
        async def block(request):
            self.endpoint_requests+=1;raise AssertionError('No real model requests in native canary')
        self._client.event_hooks['request'].append(block)
    async def call(self,*args,**kwargs):raise AssertionError('No model call, including publication')
    async def continue_action_response(self,**kwargs):
        i=len(self.calls);self.calls.append(dict(seed=kwargs['seed'],prompt=kwargs['prompt'],
            message_history=copy.deepcopy(kwargs['message_history']),maximum_tokens=kwargs['max_new_tokens']))
        assert not kwargs['prefix_token_ids']
        if i<3:
            export='export ROUND31_NATIVE_EXPORT=preserved; 'if i==0 else''
            command=export+f"printf 'PREFIX{i+1}\\n' >> {TRACE}\n";complete=False;count=10
        elif i==3:
            command=f'printf unselected > {LOSER}\n';complete=False;count=5
        elif i==4:
            command=f'test "$ROUND31_NATIVE_EXPORT" = preserved && printf "SELECTED\\n" >> {TRACE} && printf selected > {CHOSEN}\n';complete=False;count=7
        elif i==5:
            command=f'test "$ROUND31_NATIVE_EXPORT" = preserved && test ! -e {LOSER} && test -e {CHOSEN} && printf "round31-tail-confirmed\\n"\n';complete=True;count=3
        else:command='';complete=True;count=3
        assert i<=6 and self.returned_budget.allowance(kwargs['max_new_tokens'])>=count
        self.returned_budget.charge(count)
        payload=dict(analysis='Synthetic native lifecycle fixture',plan='Execute only selected live batch',
            commands=[dict(keystrokes=command,duration=.2)]if command else[],task_complete=complete)
        return LLMResponse(content=json.dumps(payload),reasoning_content='Actual synthetic fixture reasoning',
            model_name=self.model_name,usage=UsageInfo(prompt_tokens=3,completion_tokens=count,cache_tokens=0,cost_usd=0),
            prompt_token_ids=[1,2,3],completion_token_ids=list(range(i*100,i*100+count)),logprobs=[-.2]*count,
            extra=dict(generation_status='complete',target_logprobs=[-.2]*count,
                dual_logprobs=dict(base_logprobs=[-.2]*count,proposal_logprobs=[-.2]*count,seed=kwargs['seed']),
                synthetic_native_fixture=True))


class ObservedLateAdapter(SharedPrefixLatePreActionMH):
    LLM_CLASS=SyntheticLocalModel
    async def _save_checkpoint(self,branches,index,session,sample_id):
        self.observed_checkpoint_samples.append(sample_id)
        return await super()._save_checkpoint(branches,index,session,sample_id)
    async def _advance_turn_in_branch(self,turn,session,pending_completion,**kwargs):
        self.observed_live_sessions.append(id(session))
        return await super()._advance_turn_in_branch(turn,session,pending_completion,**kwargs)
    async def inspect(self,container):
        d=json.loads(await self._command('sudo docker inspect '+shlex.quote(container)))[0]
        return dict(container=container,paused=d['State']['Paused'],
            resources={k:d['HostConfig'].get(k)for k in ('Memory','MemorySwap','NanoCpus','CpuQuota','CpuPeriod','CpusetCpus','PidsLimit')})


async def main(args):
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for key in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','all_proxy'):os.environ.pop(key,None)
    os.environ['OPENAI_API_KEY']='synthetic-native-fixture-no-endpoint'
    logger.remove();logger.disable('agentbay')
    paths=TrialPaths(ROOT/'artifacts'/args.name);paths.mkdir()
    configuration=json.loads((ROOT/'artifacts/single_tail_q36_configs_round26_20261012/single-tail-training-task_000000_c19dda5b-full_guide-q36-round26-20261012.json').read_text())
    task=Task(Path(configuration['task']['path']))
    kwargs=copy.deepcopy(configuration['agent']['kwargs'])
    for key in ('selector_mode','protocol_seconds','scorer_token_reserve','selection_seed'):kwargs.pop(key,None)
    kwargs.update(api_base='http://127.0.0.1:9/v1',experience_index_path=str(SOURCE/'data/compiled_experiences.json'))
    actor=ObservedLateAdapter(logs_dir=paths.agent_dir,model_name=configuration['agent']['model_name'],**kwargs)
    actor.observed_live_sessions=[];actor.observed_checkpoint_samples=[]
    report=dict(pid=os.getpid(),phase='prepared_not_launched',passed=False,cleanup_complete=False,
        started_at=datetime.now(timezone.utc).isoformat(),real_model_API_calls=0,
        hidden_verifier_uploaded_or_executed=False,learned_scorer_used=False,
        task=task.paths.task_dir.name,source_snapshot=str(SOURCE),launch_requested=args.launch,
        original_resources=dict(cpus=task.config.environment.cpus,memory_mb=task.config.environment.memory_mb))
    target=paths.trial_dir/'report.json'
    def save():report['updated_at']=datetime.now(timezone.utc).isoformat();target.write_text(json.dumps(report,indent=2)+'\n')
    save()
    if not args.launch:
        report.update(phase='actual_constructor_prepared_zero_VM',constructor_passed=True)
        await actor._llm._client.aclose();save();print(json.dumps(dict(report=str(target),VM_calls=0)));return
    cache=ROOT/'artifacts/tmax_native_training_image_cache_public_base_retry_20261011'
    envkwargs=copy.deepcopy(configuration['environment']['kwargs']);envkwargs.update(native_image_cache=str(cache),score_before_artifact_collection=False)
    environment=SingleTailCachedEnvironment(environment_dir=task.paths.environment_dir,
        environment_name='round31-native-late-preaction',session_id=args.name,trial_paths=paths,
        task_env_config=task.config.environment,**envkwargs)
    report['phase']='native_starting';save();started=time.monotonic()
    async def local_scorer(payload):
        assert len(actor._retained.turns)==3 and len(payload['public_history_for_renderer'])==3
        assert actor._llm.calls[3]['prompt']==actor._llm.calls[4]['prompt']
        assert actor._llm.calls[3]['message_history']==actor._llm.calls[4]['message_history']
        container=actor._branches.branch_containers[actor._retained_index]
        profile=await actor.inspect(container)
        assert profile['resources']['Memory']==2147483648 and profile['resources']['NanoCpus']==1000000000
        profiles=actor.prototype_record['matched_child_profiles']
        assert len(profiles)==2 and all(p['actual']==profile['resources']for p in profiles)
        assert actor.prototype_record['absolute_sampling_deadline']==actor._protocol_deadline
        before=await actor._command('sudo docker exec '+shlex.quote(container)+' /bin/sh -c '+shlex.quote(
            f'test ! -e {CHOSEN} && test ! -e {LOSER} && cat {TRACE}'))
        assert before.strip()=='PREFIX1\nPREFIX2\nPREFIX3'
        encoded=[sections(payload['instruction'],payload['public_history_for_renderer'],c['canonical_head'])for c in payload['candidates']]
        assert all('terminal_keystrokes'in c['candidate_action']for c in encoded)
        report['selection_barrier']=dict(same_model_public_prefix=True,
            actual_prefix_file=before.strip(),actual_live_profile=profile,
            candidates_have_executed=False,history_exchanges=3,fourth_feedback_present=False,
            live_session_identity=id(actor._incumbent_session));save()
        return LocalActionPotentials(primary=0.,proposal=8.)
    actor._late_scorer=local_scorer
    try:
        await environment.start(force_build=False)
        report.update(phase='native_ready',native_import_validated=environment.build_report['native_import_validated'],
            vm_session=environment._session.session_id);save()
        await actor.setup(environment)
        original=await actor.inspect(environment._container_name)
        context=AgentContext();report['phase']='native_synthetic_actor_loop';save()
        await actor.run(task.instruction,environment,context)
        readback=await environment.exec(f'test ! -e {LOSER} && cat {TRACE} && cat {CHOSEN}',timeout_sec=30)
        assert readback.return_code==0 and readback.stdout.strip()=='PREFIX1\nPREFIX2\nPREFIX3\nSELECTED\nselected'
        assert actor._action_attempts==1 and actor._action_accepts==1 and actor._critic_requests==0
        assert len(set(actor.observed_live_sessions))==1 and len(actor.observed_live_sessions)==6
        assert len(actor._retained.turns)==6 and actor._retained.turns[-1].terminal
        assert 'round31-tail-confirmed'in actor._retained.turns[4].terminal_output
        assert actor._retained.turns[3].seed==actor._llm.calls[4]['seed']
        assert actor.returned_budget.used==48 and context.n_output_tokens==48
        assert actor._decode_ledger.incumbent_tokens==41 and actor._decode_ledger.proposal_tokens==7
        assert actor._retained_state_published and actor._publish_index==6
        assert actor._llm.endpoint_requests==0 and actor._late_scorer_error is None
        final=await actor.inspect(environment._container_name)
        assert final['resources']==original['resources']
        assert actor.prototype_record['absolute_sampling_deadline']-actor.prototype_record['protocol_entry_monotonic']==510.
        assert actor._sampling_deadline<=actor._protocol_deadline
        report.update(phase='completed',passed=True,retained_turns=6,returned_paid_tokens=48,
            generation_ledger=actor._decode_ledger.summary(),actual_context_output=48,
            prefix30_primary5_proposal7_tail6=True,same_live_Tmux_session=True,
            selected_seed=actor._retained.turns[3].seed,selected_seed_equals_actual_proposal=True,
            recorded_publication_complete=True,unselected_tools_executed=0,legacy_value_requests=0,
            original_profile=original,final_profile=final,marker_readback=readback.stdout,
            checkpoint_sample_ids=actor.observed_checkpoint_samples,endpoint_requests=0,
            original_deadline_and_bootstrap_clamp=dict(protocol_entry=actor.prototype_record['protocol_entry_monotonic'],
                absolute_deadline=actor.prototype_record['absolute_sampling_deadline'],no_reset=True),
            physical_child_profiles=actor.prototype_record['matched_child_profiles'],
            no_prefix_resampling=True,no_perturn_filesystem_replay=True,
            scope='One original c19 cached native VM; synthetic responses/local potentials only. Conditional model proposal law, learned critic and task gain not validated.');save()
    except BaseException as error:
        report.update(phase='error',passed=False,error_type=type(error).__name__,error=str(error));save();raise
    finally:
        try:await environment.stop(delete=True);report['cleanup_complete']=True
        except BaseException as error:report['cleanup_error']=type(error).__name__+': '+str(error);raise
        finally:
            await actor._llm._client.aclose();report.update(elapsed_seconds=time.monotonic()-started,
                ended_at=datetime.now(timezone.utc).isoformat());save()
    print(json.dumps(dict(report=str(target),passed=report['passed'],cleanup=report['cleanup_complete'])))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--name',default='round31_shared_prefix_late_preaction_native_c19_fixedclock_20261012')
    parser.add_argument('--launch',action='store_true');asyncio.run(main(parser.parse_args()))
