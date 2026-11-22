"""Opt-in two paid complete heads, then resource-matched offline guide tails.

The first complete native response is retained regardless of empty commands or
terminal declaration. No head is selected by reward, and no hidden label is
available until both actors stop. Fixed per-head caps define proposal pi_H.
"""
import asyncio,copy,json,time
from pathlib import Path
from paired_guide_collection import PairedGuideCollector,response_record,controller_resources,public_history,meaningful,action_counts
from power_agent.diagnostic_experience_power import TotalDecodeExhausted

class HeadBudget:
    """Independent original budget plus one fixed head allowance, not a reset."""
    def __init__(self,original,prefix_used,head_cap):
        self.original=original;self.prefix_used=prefix_used;self.head_cap=head_cap;self.head_active=True
    @property
    def used(self):return self.original.used
    @used.setter
    def used(self,value):self.original.used=value
    @property
    def limit(self):return self.original.limit
    @limit.setter
    def limit(self,value):self.original.limit=value
    def allowance(self,requested):
        allowance=self.original.allowance(requested)
        if self.head_active:
            remaining=self.head_cap-(self.used-self.prefix_used)
            if remaining<=0:raise TotalDecodeExhausted('fixed_complete_head_decode_limit')
            allowance=min(allowance,remaining)
        return allowance
    def charge(self,tokens):
        self.original.charge(tokens)
        if self.head_active and self.used-self.prefix_used>self.head_cap:
            raise RuntimeError('Backend exceeded fixed paid per-head allowance')

class HeadBarrier:
    def __init__(self,owner,secondary,overhead=0):
        self.owner=owner;self.actors=(owner,secondary);self.prefix=owner.returned_budget.used
        self.original_limit=owner.returned_budget.limit;self.overhead=overhead
        self.head_cap=min(8192,max(0,(self.original_limit-self.prefix-overhead)//2))
        self.heads={};self.event=asyncio.Event();self.error=None;self.committed=False
        for role,actor in enumerate(self.actors):
            actor.returned_budget=HeadBudget(actor.returned_budget,self.prefix,self.head_cap)
            actor._llm.returned_budget=actor.returned_budget
            actor._head_barrier=self;actor._head_role=role
        owner.collection.update(head_barrier_enabled=True,head_proposal='pi_H: unchanged native guide generation with fixed paid per-head decode cap',
            candidate_law='Native guide complete-response generation at the recorded proposal temperature, with identical fixed paid H cap and original partial-stage continuation law',
            target_law='Per-model frozen guide conditional continuation after the actual chosen raw head, its public execution/history/counters, common b, and inherited absolute deadline',
            candidate_seed_roles=[dict(role=name,sampling_seed=getattr(branch,'_sampling_seed',None),
                actual_stage_seed=owner.collection.get(key),model=getattr(branch._llm,'model_name',None),
                proposal_temperature=getattr(branch,'_proposal_temperature',None),
                frozen_guide_alpha=getattr(branch,'_fixed_alpha',None),frozen_guide_beta=getattr(branch,'_experience_beta',None))
                for name,branch,key in (('primary',owner,'primary_stage_seed'),('secondary',secondary,'secondary_stage_seed'))],
            candidate_exchangeability_established=False,
            candidate_exchangeability_note='Fixed seed roles/offsets and equal caps do not prove a swap-invariant joint candidate law or iid sampling. Native filesystem/resource/context canaries and offline finite math do not certify the actual model distribution.',
            head_cap=self.head_cap,head_rule='First native generation_status complete assistant response, including empty commands and terminal declarations; no outcome-based redraw',
            scorer_returned_tokens=overhead,scorer_present=False,head_barrier_status='waiting',
            budget_target_scope='Guide tails at common remaining b after both candidate heads and explicit scorer cost',
            fit_target_resources='Per-branch used_i plus the same tail allowance b; inherited full public state/counters and original absolute deadline',
            label_target='Candidate heads drawn under pi_H, followed by native guide at common b and the barrier remaining absolute deadline',
            collection_tail_costs_are_auxiliary=True,can_claim_shared_budget_gain=False,
            fit_allowed=False,fit_permission_blocker='Task-group protocol eligibility and per-pair completion/context/resource/verifier gates pending')
        owner._collection_save()
    def fail(self,role,error):
        if self.committed:return
        if self.error is None:self.error=f'head{role}: {type(error).__name__}: {error}'
        self.owner.collection.update(head_barrier_status='missing',head_pair_missing=self.error,fit_allowed=False)
        self.owner._collection_save();self.event.set()
    async def arrive(self,role,response):
        if role in self.heads:return response
        actor=self.actors[role]
        cost=actor.returned_budget.used-self.prefix
        self.heads[role]=dict(cost=cost,response=response_record(response),captured_monotonic=time.monotonic())
        self.owner.collection['head_records']={str(k):v for k,v in self.heads.items()}
        if len(self.heads)==2 and self.error is None:
            b=self.original_limit-self.prefix-sum(h['cost'] for h in self.heads.values())-self.overhead
            if b<0:
                self.fail(role,RuntimeError('Paid complete heads exceed original deployment returned-token cap'))
            else:
                for branch in self.actors:
                    branch.returned_budget.head_active=False
                    branch.returned_budget.limit=branch.returned_budget.used+b
                self.committed=True
                now=time.monotonic()
                self.owner.collection.update(head_barrier_status='committed',common_remaining_tokens=b,
                    head_barrier_monotonic=now,common_absolute_deadline=self.owner._sampling_deadline,
                    common_remaining_seconds=max(0.,self.owner._sampling_deadline-now),
                    branch_resource_states=[dict(used=a.returned_budget.used,limit=a.returned_budget.limit,remaining=a.returned_budget.limit-a.returned_budget.used) for a in self.actors],
                    head_barrier_enforced_branch_profiles=copy.deepcopy(self.owner.collection.get('enforced_branch_profiles')),
                    head_barrier_controller_resources=[controller_resources(a) for a in self.actors],
                    head_barrier_resource_snapshot_monotonic=now,
                    deployment_returned_token_ceiling=self.prefix+sum(h['cost'] for h in self.heads.values())+self.overhead+b)
                self.event.set()
        self.owner._collection_save()
        if not self.event.is_set():
            try:
                await asyncio.wait_for(self.event.wait(),max(0.,actor._sampling_deadline-time.monotonic()))
            except asyncio.TimeoutError as error:
                self.fail(role,error)
        if self.error is not None:raise TotalDecodeExhausted('complete_head_pair_missing: '+self.error)
        # Native partial accumulation, raw response and following tool law stay
        # in the original exact sampler; this hook makes no new model request.
        return response

class PairedHeadBarrierCollector(PairedGuideCollector):
    def __init__(self,*args,head_barrier_enabled=False,pre_tool_value_telemetry=True,**kwargs):
        self._head_barrier_enabled=head_barrier_enabled;self._head_barrier=None
        self._pre_tool_value_telemetry_enabled=pre_tool_value_telemetry
        self._pre_tool_value_telemetry_seen=set()
        super().__init__(*args,**kwargs)
    def _configure_collection_pair(self,worker):
        if self._head_barrier_enabled:HeadBarrier(self,worker,overhead=0)
    async def _select_action_response(self,state,chat,prompt,response,pending):
        if self._head_barrier is not None and self._head_role not in self._head_barrier.heads:
            response=await self._head_barrier.arrive(self._head_role,response)
        if getattr(self,'_pre_tool_value_telemetry_enabled',False):
            self._record_pre_tool_value_prefix(state,chat,prompt,response,pending)
        return response
    def _record_pre_tool_value_prefix(self,state,chat,prompt,response,pending):
        if not getattr(self,'_pre_tool_value_telemetry_enabled',False):return
        # This hook receives completed native responses before _turn_from_response
        # and before sending any keystrokes. Keep terminal and empty-command heads.
        status=(getattr(response,'extra',None)or{}).get('generation_status')
        if status!='complete':return
        actions,polls=action_counts(state.turns)
        if actions not in (0,4,8) or actions in self._pre_tool_value_telemetry_seen:return
        if self._head_barrier is None or not self._head_barrier.committed:return
        self._pre_tool_value_telemetry_seen.add(actions)
        try:
            now=time.monotonic();deadline=getattr(self,'_sampling_deadline',None)
            current=getattr(self,'_collection_current',None)
            role=getattr(self,'_head_role',None)
            record=dict(schema='actual_pre_tool_value_prefix_v1',boundary_meaningful_action_batches=actions,
                boundary_rule='First complete raw native response at native action_counts(state.turns) in fixed0/4/8, before executing its tool action; no reward/length/terminal selection',
                branch_role=role,captured_monotonic=now,
                returned_budget=dict(used=self.returned_budget.used,limit=self.returned_budget.limit,remaining=self.returned_budget.limit-self.returned_budget.used),
                original_absolute_deadline=deadline,remaining_seconds=max(0.,deadline-now)if deadline is not None else None,
                controller_resources=controller_resources(self),
                local_exact_state=dict(retained_turns=len(state.turns),native_meaningful_actions=actions,empty_polls=polls,
                    completed_nonempty_tool_batch_count=sum(meaningful(t)for t in state.turns),
                    pending_completion_before_argument=pending,
                    previous_pending_completion_after=bool(state.turns and state.turns[-1].pending_completion_after),
                    previous_terminal=bool(state.turns and state.turns[-1].terminal),
                    native_partial_state_present=state.partial is not None),
                current_raw_pre_tool_response=response_record(response),
                actual_native_hook_input_prompt=prompt,
                public_chat_messages=copy.deepcopy(getattr(chat,'messages',[])),
                original_public_root_prompt=current[2]if current is not None else None,
                input_public_history=public_history(state.turns),
                common_head_barrier_committed=getattr(self._head_barrier,'committed',None),
                scorer_present=False,hidden_verifier_read=False,
                scope='Immutable paid pre-decision snapshot, current response tokens already charged; later observations/final resource counters/labels absent')
            path=self.logs_dir/'pre_tool_value_prefixes.jsonl'
            with path.open('a')as stream:stream.write(json.dumps(record,ensure_ascii=False)+'\n')
        except Exception as error:
            # Diagnostic I/O must not replace a response, draw a new sample,
            # change resource accounting, or fail an otherwise valid actor.
            self._pre_tool_value_telemetry_write_error=type(error).__name__+': '+str(error)
    async def _extend_exact_state(self,*args,**kwargs):
        try:return await super()._extend_exact_state(*args,**kwargs)
        except BaseException as error:
            if self._head_barrier is not None:self._head_barrier.fail(self._head_role,error)
            raise
