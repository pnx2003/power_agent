"""One pre-parser stopping-prefix pair update in a single unchanged live actor."""
import asyncio
import copy
import json
import math
import random
import time

from harbor.llms.base import LLMResponse
from harbor.models.metric import UsageInfo
from power_agent.experience_sampling_ablation import SamplingComputeLLM
from power_agent.online_pair_judge_late_preaction_round33 import OnlinePairJudgeLatePreAction,reported_integer
from power_agent.shared_prefix_late_preaction_mh import LocalActionPotentials
from scripts.prototype_prefix128_coordinator_round36 import absorbed,continuation_kwargs
from scripts.tmax_source_ratio_public_renderer import native_head

PREFIX_JUDGE_SYSTEM=('Compare two raw assistant response PREFIXES against the task and actual three preceding public interactions. '
    'They are unfinished reasoning or unfinished actions, unless explicitly stopped. No candidate tools have executed. '
    'Choose the prefix more likely to lead to successful completion if the SAME current actor resumes its exact raw tokens '
    'with the stated frozen guide/controller and common finite remaining resources. Do not assume unlimited time/tokens. '
    'Do not mistake partial text for an executed action. Return exactly {"winner":"A"} or {"winner":"B"}.')


class Prefix128SamplingLLM(SamplingComputeLLM):
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        self._prefix_owner=None;self.prefix_rpc_records=[];self.prefix_started_requests=[]
        async def request_hook(request):
            serial=len(self.prefix_started_requests)+1
            request.extensions['prefix128_request_serial']=serial
            self.prefix_started_requests.append(dict(serial=serial,path=request.url.path))
        async def response_hook(response):
            await response.aread()
            try:
                body=response.json()
                if isinstance(body,list)and len(body)==1:body=body[0]
            except ValueError:body={}
            meta=body.get('meta_info')if isinstance(body,dict)else None
            usage=meta if isinstance(meta,dict)else body.get('usage')if isinstance(body,dict)else None
            usage=usage if isinstance(usage,dict)else{}
            cached=usage.get('cached_tokens')if isinstance(meta,dict)else(usage.get('prompt_tokens_details')or{}).get('cached_tokens')
            self.prefix_rpc_records.append(dict(serial=response.request.extensions.get('prefix128_request_serial'),path=response.request.url.path,status=response.status_code,
                prompt_tokens=usage.get('prompt_tokens'),completion_tokens=usage.get('completion_tokens'),cache_tokens=cached))
        self._client.event_hooks.setdefault('request',[]).append(request_hook)
        self._client.event_hooks.setdefault('response',[]).append(response_hook)

    async def continue_action_response(self,**kwargs):
        owner=self._prefix_owner
        if owner and owner._prefix_armed and not owner._prefix_consumed and not kwargs['prefix_token_ids']:
            if kwargs['max_new_tokens']>=128:
                owner._prefix_consumed=True;owner._prefix_armed=False
                return await owner._prefix_response(self,super().continue_action_response,kwargs)
            owner._prefix_armed=False
        return await super().continue_action_response(**kwargs)


class Prefix128PairJudge(OnlinePairJudgeLatePreAction):
    LLM_CLASS=Prefix128SamplingLLM

    def __init__(self,*args,pair_judge_presentation_seed=2026103602,pair_judge_selection_seed=2026103601,prefix_variant='pair_mh',**kwargs):
        if prefix_variant not in('pair_mh','same_paid_neutral'):raise ValueError('Unknown fixed prefix arm')
        self._prefix_variant=prefix_variant
        super().__init__(*args,pair_judge_presentation_seed=pair_judge_presentation_seed,
            pair_judge_selection_seed=pair_judge_selection_seed,**kwargs)
        self._pair_judge_cap=64;self._prefix_armed=self._prefix_consumed=False
        self._prefix_records=[];self._prefix_state=None;self._llm._prefix_owner=self

    @classmethod
    def name(cls):return 'shared-prefix128-pair-judge'

    def version(self):return '2026.10.12-round36-prefix128-once'

    def _sampling_target(self):return 'One stopping-prefix pair-preference update, no global single-prefix potential or stationary gain claim'

    def _prepare_action_generation(self,state,model,pending):
        self._action_generation_serial+=1
        available=self.returned_budget.limit-self.returned_budget.used
        wall=self._sampling_deadline-time.monotonic();optional=self._decode_ledger.remaining()
        self._prefix_armed=(len(state.turns)==3 and state.partial is None and not pending
            and not(state.turns and state.turns[-1].terminal)and not self._prefix_consumed
            and available>=128*2+64+1024 and wall>30+30+15+60
            and(optional is None or optional>=128+64))
        self._prefix_state=state if self._prefix_armed else None
        self._event('prefix128_gate_frozen',enabled=self._prefix_armed,public_turns=len(state.turns),
            available_returned_tokens=available,seconds_left=wall,primary_prefix_cap=128,
            proposal_prefix_cap=128,judge_cap=64,finishing_reserve=1024,tail_time_floor=60,
            absolute_deadline_not_reset=True,frozen_before_primary=True)

    async def _select_action_response(self,*args):return args[3]

    def _prefix_payload(self,current,proposal):
        history=[]
        for turn in self._prefix_state.turns:
            parsed=dict(commands=[dict(keystrokes=c.keystrokes,duration_sec=c.duration_sec)for c in turn.commands])
            history.append(dict(assistant_raw=json.dumps(native_head(turn.response,parsed),ensure_ascii=False),
                feedback_raw=json.dumps(dict(content=turn.observation,terminal_output=turn.terminal_output,
                    pending_completion_after=turn.pending_completion_after,terminal=turn.terminal),ensure_ascii=False)))
        def candidate(response):
            return dict(canonical_head=dict(raw_assistant_prefix=self._llm.tokenizer.decode(
                response.completion_token_ids or[],skip_special_tokens=False),
                returned_prefix_tokens=len(response.completion_token_ids or[]),
                stopped=absorbed(response,self._llm.stop_token_ids),
                partial=not absorbed(response,self._llm.stop_token_ids),candidate_tools_executed=0))
        return dict(instruction=self._task_instruction,frozen_training_experience=self._llm.experience_guide,
            public_history_for_renderer=history,candidates=[candidate(current),candidate(proposal)])

    async def _native_window(self,model,native,kwargs,record,label,seconds):
        before=self.returned_budget.used;start_index=len(model.prefix_rpc_records)
        request_index=len(model.prefix_started_requests);started=time.monotonic()
        try:
            async with asyncio.timeout(max(.001,min(seconds,self._sampling_deadline-time.monotonic()))):
                response=await native(**kwargs)
            observations=model.prefix_rpc_records[start_index:]
            known=sum(r['completion_tokens']for r in observations if reported_integer(r.get('completion_tokens')))
            unknown=max(0,len(model.prefix_started_requests)-request_index-len(observations))
            unknown+=sum(not reported_integer(r.get('completion_tokens'))for r in observations)
            extra=max(0,known+unknown*kwargs['max_new_tokens']-(self.returned_budget.used-before))
            if extra:
                self._decode_ledger.charge(extra,False)
                self.returned_budget.charge(extra)
            record[label]=dict(returned=True,seed=kwargs['seed'],new_tokens=response.usage.completion_tokens,
                cumulative_ID_count=len(response.completion_token_ids or[]),stopped=absorbed(response,model.stop_token_ids),
                known_RPC_output_tokens=known,unknown_request_usage_count=unknown,conservative_retry_extra_charge=extra)
            return response
        except BaseException as error:
            observations=model.prefix_rpc_records[start_index:]
            known=sum(r['completion_tokens']for r in observations if reported_integer(r.get('completion_tokens')))
            already=self.returned_budget.used-before
            missing=max(0,known-already)
            if not observations or any(not reported_integer(r.get('completion_tokens'))for r in observations):
                missing=max(missing,kwargs['max_new_tokens']-already)
            record[label]=dict(returned=False,error_type=type(error).__name__,error=str(error),
                raw_RPC_usage=observations,known_output_tokens=known,conservative_budget_extra_charge=missing,
                actual_lost_usage_unknown=not observations or any(not reported_integer(r.get('completion_tokens'))for r in observations))
            if missing:self.returned_budget.charge(missing)
            raise
        finally:
            if label=='proposal':self._proposal_spent_sec+=time.monotonic()-started

    async def _prefix_response(self,model,native,kwargs):
        original=copy.deepcopy(kwargs);record=dict(primary_cap=128,proposal_cap=128,judge_cap=64,
            prefix_public_turns=3,absolute_deadline=self._sampling_deadline,selected=None,
            acceptance_seed=self._pair_judge_selection_seed,presentation_seed=self._pair_judge_seed)
        self._prefix_records.append(record);self._late_consumed=True;self._action_attempts+=1
        short=copy.deepcopy(original);short['max_new_tokens']=128
        primary=await self._native_window(model,native,short,record,'primary',30.)
        proposed=copy.deepcopy(short);proposed['seed']=(self._sampling_seed+self._action_generation_serial*1009+17)%(2**31-1)
        before_proposal=self.returned_budget.used
        try:proposal=await self._native_window(model,native,proposed,record,'proposal',30.)
        except Exception:
            self._decode_ledger.charge(self.returned_budget.used-before_proposal,False)
            proposal=None
        selected=primary;selected_seed=short['seed']
        if proposal is not None:
            started=time.monotonic()
            try:
                async with asyncio.timeout(max(.001,min(15.,self._sampling_deadline-time.monotonic()))):
                    scores=await self._judge_prefix_pair(self._prefix_payload(primary,proposal))
                effective=scores if self._prefix_variant=='pair_mh'else LocalActionPotentials(0.,0.)
                ratio=effective.proposal-effective.primary;log_u=math.log(max(self._late_selection_rng.random(),1e-300))
                accepted=log_u<min(0.,ratio)
                if accepted:selected=proposal;selected_seed=proposed['seed']
                self._action_accepts+=accepted
                record.update(log_ratio=ratio,log_uniform=log_u,accepted=accepted,
                    variant=self._prefix_variant,raw_potentials=[scores.primary,scores.proposal],
                    effective_potentials=[effective.primary,effective.proposal])
            except Exception as error:
                self._late_scorer_error=dict(type=type(error).__name__,message=str(error))
                record['judge_fallback']=self._late_scorer_error
            finally:self._proposal_spent_sec+=time.monotonic()-started
            discarded=primary if selected is proposal else proposal
            self._decode_ledger.charge(len(discarded.completion_token_ids or[]),False)
        record.update(selected='proposal'if selected is proposal else'primary',selected_prefix_seed=selected_seed,
            selected_prefix_IDs=list(selected.completion_token_ids or[]),tools_executed_for_prefixes=0,
            primary_prefix_IDs=list(primary.completion_token_ids or[]),
            proposal_prefix_IDs=list(proposal.completion_token_ids or[])if proposal is not None else None)
        if absorbed(selected,model.stop_token_ids):
            final=selected
            if proposal is not None:self._aux_responses.append(primary if selected is proposal else proposal)
        else:
            self._aux_responses.append(primary)
            if proposal is not None:self._aux_responses.append(proposal)
            count=len(selected.completion_token_ids or[])
            allowance=min(original['max_new_tokens']-count,self.returned_budget.limit-self.returned_budget.used,
                model.max_tokens-count)
            if allowance<=0:raise TimeoutError('Selected raw prefix retained; no remaining native tail budget')
            tail=continuation_kwargs(original,selected,selected_seed+count,allowance)
            final=await self._native_window(model,native,tail,record,'chosen_tail',self._sampling_deadline-time.monotonic())
        final.extra=dict(final.extra or{},late_preaction_proposal_seed=selected_seed,
            prefix128_selected_seed=selected_seed,prefix128_once=True)
        self._event('prefix128_pair_selection',**record,pair_preference_only=True,kappa=1.,
            generation_seed_law_unchanged_for_primary=True,no_global_potential_claim=True)
        return final

    async def _judge_prefix_pair(self,payload):
        if len(payload['public_history_for_renderer'])!=3 or len(payload['candidates'])!=2:
            raise ValueError('Judge requires exactly three real public turns and two unexecuted candidates')
        order=[0,1]
        if random.Random(self._pair_judge_seed).getrandbits(1):order.reverse()
        public=dict(instruction=payload['instruction'],
            public_history=payload['public_history_for_renderer'],
            future_continuation_policy=dict(same_current_actor=True,
                frozen_training_experience=payload['frozen_training_experience'],
                original_controller='Native terminal agent, same guide/temperature1/action guard and remaining global returned budget, with no further proposal or judge opportunity',
                original_total_returned_token_cap=self.returned_budget.limit,
                original_action_guard=self._meaningful_action_limit,
                original_repeated_action_guard=self.repeated_action_limit),
            common_resources_after_both_paid_action_responses=dict(
                actual_returned_tokens_remaining=self.returned_budget.limit-self.returned_budget.used,
                conservative_future_token_floor=max(0,self.returned_budget.limit-self.returned_budget.used-64),
                conservative_future_sampling_seconds_floor=max(0.,self._sampling_deadline-time.monotonic()-15.),
                absolute_sampling_deadline_monotonic=self._sampling_deadline,
                publication_reserve_seconds=90.),
            actions={label:payload['candidates'][index]['canonical_head']
                for label,index in zip(('A','B'),order,strict=True)})
        record=dict(presentation_seed=self._pair_judge_seed,presentation_original_indices=order,
            started=True,returned_response=False,returned_usage=None,
            actual_completion_tokens=None,global_budget_charge=None,
            inference_kind='one_standard_chat_no_logprobs_no_token_ids',
            auxiliary_token_limit=64,temperature=0.,enable_thinking=False)
        self._pair_judge_records.append(record)
        started=time.monotonic()
        try:
            response=await self._llm._client.post(
                self._llm.api_base.rstrip('/').removesuffix('/v1')+'/v1/chat/completions',
                timeout=min(15.,max(.001,self._sampling_deadline-time.monotonic())),
                json=dict(model=self._llm.model_name.removeprefix('openai/'),
                    messages=[dict(role='system',content=PREFIX_JUDGE_SYSTEM),
                        dict(role='user',content=json.dumps(public,ensure_ascii=False))],
                    max_tokens=64,temperature=0.,seed=self._pair_judge_seed,
                    chat_template_kwargs={'enable_thinking':False},response_format={'type':'json_object'}))
            record.update(returned_response=True,http_status=response.status_code)
            try:data=response.json()
            except ValueError:data={}
            usage=data.get('usage')if isinstance(data,dict)else None
            usage=usage if isinstance(usage,dict)else {}
            completion=usage.get('completion_tokens');prompt=usage.get('prompt_tokens')
            cached=(usage.get('prompt_tokens_details')or{}).get('cached_tokens')
            known=reported_integer(completion)
            # An unreported count cannot become a zero. Keep actual fee unknown,
            # and conservatively consume its predeclared 64-token reservation.
            charge=completion if known else 64
            record.update(returned_usage=usage,actual_completion_tokens=completion if known else None,
                global_budget_charge=charge,unknown_usage_conservative_reserve_charged=not known,
                input_tokens=prompt if reported_integer(prompt)else None,
                cache_tokens=cached if reported_integer(cached)else None)
            self._decode_ledger.charge(charge,False)
            self.returned_budget.charge(charge)
            choices=data.get('choices')or[]
            choice=choices[0]if choices else {}
            content=(choice.get('message')or{}).get('content')or''
            record.update(raw_content=content,finish_reason=choice.get('finish_reason'))
            self._aux_responses.append(LLMResponse(content=content,model_name=self._llm.model_name,
                usage=UsageInfo(prompt_tokens=prompt if reported_integer(prompt)else 0,
                    completion_tokens=completion if known else 0,
                    cache_tokens=cached if reported_integer(cached)else 0,cost_usd=0.),
                extra=dict(pair_judge=True,reported_usage=usage,usage_unknown=not known,
                    global_budget_charge=charge,presentation_original_indices=order)))
            response.raise_for_status()
            if not known:raise ValueError('Judge response completion usage missing; primary protected')
            if completion>64:raise ValueError('Judge backend exceeded its fixed requested cap')
            if choice.get('finish_reason')!='stop':raise ValueError('Judge response partial or unknown completion boundary')
            decision=json.loads(content)
            if not isinstance(decision,dict)or set(decision)!={'winner'}or decision['winner']not in ('A','B'):
                raise ValueError('Judge did not return strict winner A/B JSON')
            winner=order[0 if decision['winner']=='A'else 1]
            record.update(valid_preference=True,winner=decision['winner'],winner_original_index=winner)
            return LocalActionPotentials(primary=float(winner==0),proposal=float(winner==1))
        except BaseException as error:
            if record['global_budget_charge']is None:
                record.update(global_budget_charge=64,unknown_usage_conservative_reserve_charged=True)
                self._decode_ledger.charge(64,False)
                self.returned_budget.charge(64)
            record.update(valid_preference=False,error_type=type(error).__name__,error=str(error))
            raise
        finally:
            record['wall_seconds']=time.monotonic()-started


    async def run(self,instruction,environment,context):
        try:return await super().run(instruction,environment,context)
        finally:
            context.metadata['prefix128_once']=dict(records=self._prefix_records,
                actual_judge_records=self._pair_judge_records,returned_budget_used=self.returned_budget.used,
                native_RPC_usage=self._llm.prefix_rpc_records,clock_not_reset=True,
                no_candidate_tools=True,no_prefix_environment_replay=True,no_global_stationarity_or_gain_claim=True)
