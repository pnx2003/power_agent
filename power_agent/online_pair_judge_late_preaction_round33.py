"""One fourth-boundary, current-actor pair judgment; no global potential claim."""
import json
import random
import time

from harbor.llms.base import LLMResponse
from harbor.models.metric import UsageInfo
from power_agent.shared_prefix_late_preaction_mh import SharedPrefixLatePreActionMH,LocalActionPotentials
from scripts.prototype_round25_same_slot_single_tail import SameSlotSingleTailPrototype

JUDGE_SYSTEM=('Compare two proposed next terminal actions against the requested task and the '
    'three actual preceding public interactions. Neither candidate action has executed. '
    'Choose the action more likely to support eventual completion when the SAME current actor '
    'continues with the stated frozen experience guide, original controller and finite common resources. '
    'Do not assume unlimited continuation time or tokens. '
    'Use the observed evidence; a candidate claim is not a verified result. '
    'Return exactly one JSON object with one key: {"winner":"A"} or {"winner":"B"}.')


def reported_integer(value):
    return isinstance(value,int)and not isinstance(value,bool)and value>=0


class OnlinePairJudgeLatePreAction(SharedPrefixLatePreActionMH):
    def __init__(self,*args,pair_judge_presentation_seed=2026103202,pair_judge_selection_seed=None,**kwargs):
        self._pair_judge_seed=int(pair_judge_presentation_seed)
        self._pair_judge_selection_seed=None if pair_judge_selection_seed is None else int(pair_judge_selection_seed)
        self._pair_judge_records=[]
        self._pair_judge_cap=256
        kwargs.update(action_proposal_tokens=2048,action_proposal_timeout_sec=60.,
            action_score_timeout_sec=30.)
        super().__init__(*args,injected_scorer=self._judge_pair,
            selection_rng=None if self._pair_judge_selection_seed is None else random.Random(self._pair_judge_selection_seed),**kwargs)
        self._public_value_score_backend='one_standard_chat_pair_judge'
        self._late_encoder_results=[]  # No encoder is called by this arm.

    @classmethod
    def name(cls):return 'online-pair-judge-late-preaction-mh-independent-acceptance'

    def version(self):return '2026.10.12-round33-independent-acceptance-once'

    def _sampling_target(self):
        return 'One pair-dependent preference acceptance, not a global single-action Gibbs potential or invariance certificate'

    def _event(self,kind,**values):
        if kind=='late_preaction_selection':
            values['conditional_density_claim']='None: this preference is a measurable function of the presented pair, not a fixed single-action potential'
            values['pair_preference_only']=True
            values['acceptance_selection_seed']=self._pair_judge_selection_seed
        return super()._event(kind,**values)

    def _prepare_action_generation(self,state,model,pending):
        # The native hook and gate remain unchanged. Subtract the critic reserve
        # before seeing primary; primary outside this smaller domain is protected.
        super()._prepare_action_generation(state,model,pending)
        available=self.returned_budget.limit-self.returned_budget.used
        credit=self._decode_ledger.remaining()
        limits=[2048,max(0,(available-1024-self._pair_judge_cap)//2)]
        if credit is not None:limits.append(max(0,credit-self._pair_judge_cap))
        self._action_domain_limit=min(limits)if self._late_armed else 0
        self._action_frozen_resources.update(proposal_reply_cap=self._action_domain_limit,
            judge_returned_token_reserve=self._pair_judge_cap)
        self._event('online_pair_judge_domain_frozen',
            maximum_eligible_response_tokens=self._action_domain_limit,
            judge_token_reserve=256,finishing_token_reserve=1024,
            frozen_before_primary=True,proposal_seconds=60.,judge_seconds=30.,
            original_absolute_clock_not_reset=True)

    async def _judge_pair(self,payload):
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
                conservative_future_token_floor=max(0,self.returned_budget.limit-self.returned_budget.used-256),
                conservative_future_sampling_seconds_floor=max(0.,self._sampling_deadline-time.monotonic()-30.),
                absolute_sampling_deadline_monotonic=self._sampling_deadline,
                publication_reserve_seconds=90.),
            actions={label:payload['candidates'][index]['canonical_head']
                for label,index in zip(('A','B'),order,strict=True)})
        record=dict(presentation_seed=self._pair_judge_seed,presentation_original_indices=order,
            started=True,returned_response=False,returned_usage=None,
            actual_completion_tokens=None,global_budget_charge=None,
            inference_kind='one_standard_chat_no_logprobs_no_token_ids',
            auxiliary_token_limit=256,temperature=0.,enable_thinking=False)
        self._pair_judge_records.append(record)
        started=time.monotonic()
        try:
            response=await self._llm._client.post(
                self._llm.api_base.rstrip('/').removesuffix('/v1')+'/v1/chat/completions',
                timeout=min(30.,max(.001,self._sampling_deadline-time.monotonic())),
                json=dict(model=self._llm.model_name.removeprefix('openai/'),
                    messages=[dict(role='system',content=JUDGE_SYSTEM),
                        dict(role='user',content=json.dumps(public,ensure_ascii=False))],
                    max_tokens=256,temperature=0.,seed=self._pair_judge_seed,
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
            # and conservatively consume its predeclared 256-token reservation.
            charge=completion if known else 256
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
            if completion>256:raise ValueError('Judge backend exceeded its fixed requested cap')
            if choice.get('finish_reason')!='stop':raise ValueError('Judge response partial or unknown completion boundary')
            decision=json.loads(content)
            if not isinstance(decision,dict)or set(decision)!={'winner'}or decision['winner']not in ('A','B'):
                raise ValueError('Judge did not return strict winner A/B JSON')
            winner=order[0 if decision['winner']=='A'else 1]
            record.update(valid_preference=True,winner=decision['winner'],winner_original_index=winner)
            return LocalActionPotentials(primary=float(winner==0),proposal=float(winner==1))
        except BaseException as error:
            if record['global_budget_charge']is None:
                record.update(global_budget_charge=256,unknown_usage_conservative_reserve_charged=True)
                self._decode_ledger.charge(256,False)
                self.returned_budget.charge(256)
            record.update(valid_preference=False,error_type=type(error).__name__,error=str(error))
            raise
        finally:
            record['wall_seconds']=time.monotonic()-started

    async def _search_saved(self,*args,**kwargs):
        try:return await super()._search_saved(*args,**kwargs)
        except BaseException as error:
            SameSlotSingleTailPrototype._publish_first_interrupted_action(self,error)
            raise

    async def run(self,instruction,environment,context):
        try:return await super().run(instruction,environment,context)
        finally:
            context.metadata['online_pair_judge']=dict(records=self._pair_judge_records,
                total_actual_known_judge_completion_tokens=sum(r['actual_completion_tokens']or 0 for r in self._pair_judge_records),
                actual_judge_output_unknown=any(r['actual_completion_tokens']is None for r in self._pair_judge_records),
                total_global_budget_judge_charge=sum(r['global_budget_charge']or 0 for r in self._pair_judge_records),
                pair_dependence_not_global_potential=True,one_serial_model_request_at_a_time=True,
                full_budget_gain_unproved=True)
