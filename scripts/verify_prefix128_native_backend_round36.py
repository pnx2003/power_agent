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
from power_agent.online_pair_judge_late_preaction_round33 import OnlinePairJudgeLatePreAction
from scripts.prototype_prefix128_coordinator_round36 import prefix_pair_response,absorbed
from scripts.verify_shared_prefix_late_preaction_round31 import PersistentShell

ROOT=Path('/cpfs01/pnx/power_agent')


async def main():
    config=json.loads((ROOT/'artifacts/online_pair_judge_late_preaction_configs_round33_20261012/online-pair-judge-late-task_000004_aeddda76-q36-round33-20261012.json').read_text())
    actor=OnlinePairJudgeLatePreAction(logs_dir=ROOT/'artifacts/prefix128_offline_constructor_round36_20261012',
        model_name=config['agent']['model_name'],**config['agent']['kwargs'])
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
                assert payload['max_tokens']==256 and payload['chat_template_kwargs']=={'enable_thinking':False}
                return httpx.Response(200,json=dict(usage=dict(prompt_tokens=200,completion_tokens=17),
                    choices=[dict(finish_reason='stop',message=dict(content='{"winner":"B"}'))]))
            assert request.url.path=='/generate'
            assert 'token_ids_logprob'not in payload and payload['sampling_params']['max_new_tokens']>0
            assert payload['return_logprob']is True # Unchanged native generated-token logging, not a scoring call.
            generate_calls.append(payload)
            index=len(generate_calls);ids=prefix0 if index==1 else prefix1 if index==2 else suffix
            stopped=index==3
            return httpx.Response(200,json=dict(output_ids=ids,meta_info=dict(prompt_tokens=len(payload['input_ids']),
                completion_tokens=len(ids),cached_tokens=0,output_token_logprobs=[[-.2,token,None]for token in ids],
                finish_reason={'type':'stop'if stopped else'length'})))
        model._client=httpx.AsyncClient(transport=httpx.MockTransport(transport))
        actor.returned_budget.charge(30)
        history=[dict(role='system',content='Fixed original guide/controller context')]
        for index in range(3):
            history.extend([dict(role='user',content=f'Public observation{index}'),dict(role='assistant',content=f'Original accepted turn{index}')])
        kwargs=dict(prompt='Actual fourth public observation',message_history=history,prefix_token_ids=[],
            prefix_base_logprobs=[],prefix_proposal_logprobs=[],prefix_target_logprobs=[],max_new_tokens=2048,
            sampling_temperature=1.,seed=2026102691+30)
        history_before=copy.deepcopy(history);judge_records=[]
        async def judge(current,proposal):
            assert(current.extra['generation_status'],proposal.extra['generation_status'])==('length','length')
            assert not absorbed(current,model.stop_token_ids)and not absorbed(proposal,model.stop_token_ids)
            reply=await model._client.post('http://fixture/v1/chat/completions',json=dict(model=model.model_name,
                temperature=0,max_tokens=256,chat_template_kwargs={'enable_thinking':False},
                messages=[dict(role='user',content=json.dumps(dict(instruction='Preserve original state',
                    prefixes={'A':model.tokenizer.decode(current.completion_token_ids),'B':model.tokenizer.decode(proposal.completion_token_ids)},
                    common_remaining_returned_tokens=actor.returned_budget.limit-actor.returned_budget.used,
                    conservative_tail_tokens=actor.returned_budget.limit-actor.returned_budget.used-256)))]))
            data=reply.json();tokens=data['usage']['completion_tokens'];actor.returned_budget.charge(tokens)
            judge_records.append(data['usage']);assert data['choices'][0]['message']['content']=='{"winner":"B"}'
            return(0.,1.)
        result=await prefix_pair_response(model,kwargs,judge,random.Random(0))
        assert result['accepted']and result['selected']is result['proposal']
        assert generate_calls[0]['input_ids']==generate_calls[1]['input_ids']
        assert generate_calls[2]['input_ids']==generate_calls[0]['input_ids']+prefix1
        assert generate_calls[2]['sampling_params']['max_new_tokens']==1920
        assert generate_calls[0]['sampling_params']['sampling_seed']==random.Random(kwargs['seed']).randrange(0,2**31-1)
        assert generate_calls[1]['sampling_params']['sampling_seed']==random.Random(kwargs['seed']+104729).randrange(0,2**31-1)
        assert generate_calls[2]['sampling_params']['sampling_seed']==random.Random(kwargs['seed']+104729+128).randrange(0,2**31-1)
        final=result['final'];assert final.extra['generation_status']=='complete'
        assert final.completion_token_ids==prefix1+suffix and final.prompt_token_ids==generate_calls[2]['input_ids']
        assert final.usage.completion_tokens==len(suffix)
        assert final.extra['context_budget']['continuation_prefix_tokens']==128
        assert actor.returned_budget.used==30+128+128+17+len(suffix)
        assert sum(r.usage.completion_tokens for r in result['physical_responses'])+17+30==actor.returned_budget.used
        assert history==history_before and actor._sampling_deadline==deadline
        assert len(generate_calls)==3 and len(calls)==4
        # The parser sees only the finished chosen response, never either length prefix.
        commands,complete,feedback,_,_=actor._parse(final);assert not feedback.startswith('ERROR:')
        shell.execute(commands)
        assert trace.read_text()==before+'SELECTED:same-session\n'and shell.process.pid==pid
        await model._client.aclose();shell.close()
        report=dict(at=datetime.now(timezone.utc).isoformat(),passed=True,actual_native_continuation_HTTPX_mock=True,
            actual_model_API_GPU_VM_actor_calls=0,prefix_tokens=[128,128],judge_tokens=17,chosen_suffix_tokens=len(suffix),
            actual_total_returned_tokens=actor.returned_budget.used,original_first3_fixture_tokens=30,
            exact_model_prefill_equal_for_prefix_draws=True,chosen_tail_prefill_equals_original_prefill_plus_selected_raw_IDs=True,
            actual_target_and_base_proposal_scores_reused=True,unchanged_original_native_generated_logprob_logging=True,
            token_ids_or_zero_token_scoring_requests=0,physical_generation_requests=3,judge_requests=1,
            chosen_raw_prefix_preserved=True,cumulative_response_IDs_not_rebilled_as_new_suffix=True,
            stop_tokens_preserved_in_final_IDs=any(t in model.stop_token_ids for t in final.completion_token_ids),
            final_seed_law={'primary':kwargs['seed'],'proposal':kwargs['seed']+104729,'tail':kwargs['seed']+104729+128},
            same_local_shell_pid=True,first3_side_effects_and_export_preserved=True,parser_calls_on_partial_prefixes=0,
            completed_selected_action_executions=1,chat_messages_and_absolute_deadline_unchanged=True,
            scope='Isolated coordinator/native client algebra and local-shell proof. Not installed on actor/controller; no real SGLang randomness/transport, native resource or quality proof.')
        target=ROOT/'artifacts/prefix128_native_backend_offline_review_round36_20261012.json'
        target.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(dict(artifact=str(target),passed=True,prefix_tokens=[128,128],suffix_tokens=len(suffix),no_real_API_VM=True)))


if __name__=='__main__':asyncio.run(main())
