"""Actual frozen native continuation methods with HTTPX mock, zero network/VM."""
import os
os.environ['LITELLM_LOCAL_MODEL_COST_MAP']='True'
os.environ['OPENAI_API_KEY']='offline-fixture-no-rpc'
import asyncio
import copy
from datetime import datetime,timezone
import json
from pathlib import Path
import random
import shlex
import tempfile
import time
import httpx
from power_agent.prefix128_pair_judge_round36 import Prefix128PairJudge
from power_agent.sampling_cost import DecodeLedger
from scripts.verify_shared_prefix_late_preaction_round31 import response as fixture_response
from scripts.prototype_prefix128_coordinator_round36 import prefix_pair_response,absorbed
from scripts.verify_shared_prefix_late_preaction_round31 import PersistentShell

ROOT=Path('/cpfs01/pnx/power_agent')


async def main(variant):
    config=json.loads((ROOT/'artifacts/online_pair_judge_late_preaction_configs_round33_20261012/online-pair-judge-late-task_000004_aeddda76-q36-round33-20261012.json').read_text())
    (ROOT/'artifacts/prefix128_offline_constructor_round36_20261012').mkdir(exist_ok=True)
    actor=Prefix128PairJudge(logs_dir=ROOT/'artifacts/prefix128_offline_constructor_round36_20261012',
        model_name=config['agent']['model_name'],**dict(config['agent']['kwargs'],prefix_variant=variant,
            pair_judge_selection_seed=2026103601+104729*8,pair_judge_presentation_seed=2026103602+104729*8))
    model=actor._llm;await model._client.aclose()
    model.configure_experience('Frozen fixture guide',1.,1.)
    model.api_base='http://fixture';actor._sampling_deadline=time.monotonic()+510
    deadline=actor._sampling_deadline
    prefix0=model.tokenizer.encode('Primary thought ' * 100).ids[:128]
    prefix1=model.tokenizer.encode('Proposal thought ' * 100).ids[:128]
    assert len(prefix0)==len(prefix1)==128
    shell=PersistentShell();pid=shell.process.pid
    with tempfile.TemporaryDirectory(prefix='prefix128-round36-')as temp:
        trace=Path(temp)/'trace'
        for index in range(3):
            command=("export PREFIX128_EXPORT='same-session'; "if index==0 else'')+f"printf 'PREFIX{index+1}\\n' >> {shlex.quote(str(trace))}"
            from types import SimpleNamespace
            shell.execute([SimpleNamespace(keystrokes=command)])
        before=trace.read_text()
        command=f"printf 'SELECTED:%s\\n' \"$PREFIX128_EXPORT\" >> {shlex.quote(str(trace))}\n"
        suffix=model.tokenizer.encode('</think>\n'+json.dumps(dict(analysis='Only selected full response',plan='One action',
            commands=[dict(keystrokes=command,duration=.1)],task_complete=False))+'<|im_end|>').ids
        calls=[];generate_calls=[]
        def transport(request):
            payload=json.loads(request.content);calls.append(dict(path=request.url.path,payload=copy.deepcopy(payload)))
            assert trace.read_text()==before
            if request.url.path=='/v1/chat/completions':
                assert payload['max_tokens']==64 and payload['chat_template_kwargs']=={'enable_thinking':False}
                public=json.loads(payload['messages'][1]['content'])
                winner=next(label for label,head in public['actions'].items()if 'Primary thought'in head['raw_assistant_prefix'])
                return httpx.Response(200,json=dict(usage=dict(prompt_tokens=200,completion_tokens=17),
                    choices=[dict(finish_reason='stop',message=dict(content=json.dumps({'winner':winner})))]))
            assert request.url.path=='/generate'
            assert 'token_ids_logprob'not in payload and payload['sampling_params']['max_new_tokens']>0
            assert payload['return_logprob']is True # Unchanged native generated-token logging, not a scoring call.
            generate_calls.append(payload)
            index=len(generate_calls);ids=prefix0 if index==1 else prefix1 if index==2 else suffix
            stopped=index==3
            return httpx.Response(200,json=dict(output_ids=ids,meta_info=dict(prompt_tokens=len(payload['input_ids']),
                completion_tokens=len(ids),cached_tokens=0,output_token_logprobs=[[-.2,token,None]for token in ids],
                finish_reason={'type':'stop'if stopped else'length'})))
        hooks=model._client.event_hooks
        model._client=httpx.AsyncClient(transport=httpx.MockTransport(transport),event_hooks=hooks)
        actor.returned_budget.charge(30)
        history=[dict(role='system',content='Fixed original guide/controller context')]
        for index in range(3):
            history.extend([dict(role='user',content=f'Public observation{index}'),dict(role='assistant',content=f'Original accepted turn{index}')])
        kwargs=dict(prompt='Actual fourth public observation',message_history=history,prefix_token_ids=[],
            prefix_base_logprobs=[],prefix_proposal_logprobs=[],prefix_target_logprobs=[],max_new_tokens=2048,
            sampling_temperature=1.,seed=2026102691+30)
        history_before=copy.deepcopy(history);judge_records=[]
        from types import SimpleNamespace
        turns=[]
        for index in range(3):
            raw=fixture_response(f'printf PREFIX{index+1}\n',10);cmd,complete,_,_,_=actor._parse(raw)
            turns.append(SimpleNamespace(response=raw,commands=cmd,complete=complete,observation='Actual fixture public observation',terminal_output='',pending_completion_after=False,terminal=False))
        state=SimpleNamespace(turns=turns,partial=None)
        actor._task_instruction='Preserve original state and export';actor._proposal_spent_sec=0.
        actor._decode_ledger=DecodeLedger(proposal_token_limit=32768);actor._decode_ledger.charge(30,True)
        actor._prepare_action_generation(state,model,False)
        assert actor._prefix_armed
        final=await model.continue_action_response(**kwargs)
        result=actor._prefix_records[0]
        assert result['selected']==('proposal'if variant=='same_paid_neutral'else'primary')
        assert result['raw_potentials']==[1.,0.]and result['effective_potentials']==([0.,0.]if variant=='same_paid_neutral'else[1.,0.])
        actor._decode_ledger.charge(len(final.completion_token_ids),True)
        assert generate_calls[0]['input_ids']==generate_calls[1]['input_ids']
        selected_ids=prefix1 if variant=='same_paid_neutral'else prefix0
        assert generate_calls[2]['input_ids']==generate_calls[0]['input_ids']+selected_ids
        assert generate_calls[2]['sampling_params']['max_new_tokens']==1920
        assert generate_calls[0]['sampling_params']['sampling_seed']==random.Random(kwargs['seed']).randrange(0,2**31-1)
        assert generate_calls[1]['sampling_params']['sampling_seed']==random.Random((actor._sampling_seed+actor._action_generation_serial*1009+17)%(2**31-1)).randrange(0,2**31-1)
        selected_seed=(actor._sampling_seed+actor._action_generation_serial*1009+17)%(2**31-1)if variant=='same_paid_neutral'else kwargs['seed']
        assert generate_calls[2]['sampling_params']['sampling_seed']==random.Random(selected_seed+128).randrange(0,2**31-1)
        assert final.extra['generation_status']=='complete'
        assert final.completion_token_ids==selected_ids+suffix and final.prompt_token_ids==generate_calls[2]['input_ids']
        assert final.usage.completion_tokens==len(suffix)
        assert final.extra['context_budget']['continuation_prefix_tokens']==128
        assert actor.returned_budget.used==30+128+128+17+len(suffix)
        assert sum(r.usage.completion_tokens for r in actor._aux_responses)+final.usage.completion_tokens+30==actor.returned_budget.used
        assert history==history_before and actor._sampling_deadline==deadline
        assert len(generate_calls)==3 and len(calls)==4
        assert actor._decode_ledger.incumbent_tokens+actor._decode_ledger.proposal_tokens==actor.returned_budget.used
        # The parser sees only the finished chosen response, never either length prefix.
        commands,complete,feedback,_,_=actor._parse(final);assert not feedback.startswith('ERROR:')
        shell.execute(commands)
        assert trace.read_text()==before+'SELECTED:same-session\n'and shell.process.pid==pid
        await model._client.aclose();shell.close()
        report=dict(at=datetime.now(timezone.utc).isoformat(),passed=True,actual_native_continuation_HTTPX_mock=True,actual_full_adapter_interceptor=True,variant=variant,actual_prefix_selection=result,
            actual_model_API_GPU_VM_actor_calls=0,prefix_tokens=[128,128],judge_tokens=17,chosen_suffix_tokens=len(suffix),
            actual_total_returned_tokens=actor.returned_budget.used,original_first3_fixture_tokens=30,
            exact_model_prefill_equal_for_prefix_draws=True,chosen_tail_prefill_equals_original_prefill_plus_selected_raw_IDs=True,
            actual_target_and_base_proposal_scores_reused=True,unchanged_original_native_generated_logprob_logging=True,
            token_ids_or_zero_token_scoring_requests=0,physical_generation_requests=3,judge_requests=1,
            chosen_raw_prefix_preserved=True,cumulative_response_IDs_not_rebilled_as_new_suffix=True,
            stop_tokens_preserved_in_final_IDs=any(t in model.stop_token_ids for t in final.completion_token_ids),
            final_seed_law={'primary':kwargs['seed'],'proposal':(actor._sampling_seed+actor._action_generation_serial*1009+17)%(2**31-1),'tail':selected_seed+128},
            same_local_shell_pid=True,first3_side_effects_and_export_preserved=True,parser_calls_on_partial_prefixes=0,
            completed_selected_action_executions=1,chat_messages_and_absolute_deadline_unchanged=True,
            scope='Isolated coordinator/native client algebra and local-shell proof. Not installed on actor/controller; no real SGLang randomness/transport, native resource or quality proof.')
        target=ROOT/f'artifacts/prefix128_controlled_{variant}_offline_review_round36_20261012.json'
        target.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(dict(artifact=str(target),passed=True,prefix_tokens=[128,128],suffix_tokens=len(suffix),no_real_API_VM=True)))


if __name__=='__main__':
    for variant in ('pair_mh','same_paid_neutral'):asyncio.run(main(variant))
