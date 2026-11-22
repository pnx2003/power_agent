"""Opt-in auxiliary common-budget tails after four native action batches.

This defines a NEW capped bridge proposal. It does not deploy a selector, reuse
old midpoint labels, or change an existing initial-head collection run.
"""
import asyncio
import copy
import json
import time

from paired_head_barrier_collection import PairedHeadBarrierCollector
from paired_guide_collection import action_counts, controller_resources, public_history, response_record
from power_agent.diagnostic_experience_power import TotalDecodeExhausted


class MidpointBarrier:
    def __init__(self, owner, secondary):
        self.owner = owner
        self.actors = (owner, secondary)
        self.event = asyncio.Event()
        self.initial_used = None
        self.arrivals = {}
        self.resumed = {}
        self.error = None
        self.committed = False
        for actor in self.actors:
            actor._midpoint_barrier = self
        owner.collection.update(midpoint_barrier_enabled=True, midpoint_action_batches=4,
            midpoint_status='waiting_for_initial_heads', fit_allowed=False,
            bridge_proposal='Native guide with per-branch post-head cap floor(b0/2), including all partial/complete responses',
            midpoint_target='Actual frozen guide continuation after the paid four-action response, at common bMid and inherited deadline, with actual paused native branch state',
            target_law='New capped bridge followed by common-midpoint-budget auxiliary guide tails; official grading follows both actors, not an asserted solo-promotion law',
            label_target='Individual official reward under the recorded paired waiting/unpause/after-both-actors grading law; transport to solo deployment unproved',
            midpoint_auxiliary_two_tail_costs=True,
            midpoint_is_deployed_selector=False)

    def initialize(self):
        if self.initial_used is not None:
            return
        head = self.owner._head_barrier
        if not head.committed:
            raise RuntimeError('Midpoint bridge requires both paid initial heads')
        self.initial_used = [a.returned_budget.used for a in self.actors]
        self.b0 = head.original_limit-head.prefix-sum(h['cost'] for h in head.heads.values())-head.overhead
        self.bridge_cap = self.b0//2
        for actor in self.actors:
            actor.returned_budget.limit = actor.returned_budget.used+self.bridge_cap
        self.owner.collection.update(midpoint_status='bridging',
            midpoint_initial_used=list(self.initial_used), midpoint_initial_common_b=self.b0,
            midpoint_bridge_cap_per_branch=self.bridge_cap,
            midpoint_bridge_limits=[a.returned_budget.limit for a in self.actors],
            midpoint_initialize_monotonic=time.monotonic())
        self.owner._collection_save()

    def fail(self, role, error):
        if self.committed:
            return
        if self.error is None:
            self.error = f'branch{role}: {type(error).__name__}: {error}'
        self.owner.collection.update(midpoint_status='missing', midpoint_missing_reason=self.error,
                                     fit_allowed=False)
        self.owner._collection_save()
        self.event.set()

    async def _settle_pause_and_resume(self, role, container, pause_task):
        pause_error = None
        try:
            await pause_task
        except BaseException as error:
            pause_error = error
        try:
            # Wait for the owned pause request, including its SDK thread, before
            # restoring. Otherwise a late pause can undo an earlier unpause.
            await self.actors[role]._environment._unpause_branch_parent(container)
            self.resumed[role] = time.monotonic()
            self.owner.collection.update(midpoint_resumed_roles=dict(self.resumed),
                midpoint_all_owned_containers_resumed=len(self.resumed)==2)
            if pause_error is not None:
                raise pause_error
        except BaseException as error:
            self.error = f'branch{role} control: {type(error).__name__}: {error}'
            self.owner.collection.update(midpoint_status='invalid_after_commit' if self.committed else 'missing',
                midpoint_resume_error=self.error, midpoint_all_owned_containers_resumed=False, fit_allowed=False)
            raise
        finally:
            self.owner._collection_save()

    async def arrive(self, role, state, chat, prompt, response, pending):
        if role in self.arrivals:
            return response
        actor = self.actors[role]
        container = actor._branches.branch_containers[role]
        pause_task = None
        try:
            if self.error is not None:
                raise TotalDecodeExhausted(self.error)
            spent = actor.returned_budget.used-self.initial_used[role]
            if not 0 <= spent <= self.bridge_cap:
                raise RuntimeError('Actual returned bridge charge exceeded its preallocated cap')
            # Freeze the owned live container, including its processes. This is
            # not a filesystem clone or a claim about external service state.
            pause_task = asyncio.create_task(actor._environment._pause_branch_parent(container))
            await asyncio.shield(pause_task)
            now = time.monotonic()
            record = dict(branch_role=role, boundary_action_batches=4,
                bridge_returned_tokens=spent, branch_used_tokens=actor.returned_budget.used,
                arrival_monotonic=now, absolute_deadline=actor._sampling_deadline,
                controller_resources=controller_resources(actor),
                input_public_history=public_history(state.turns),
                public_chat_messages=copy.deepcopy(chat.messages), input_prompt=prompt,
                pending_completion_before=pending, current_raw_response=response_record(response),
                native_container_paused=True, hidden_verifier_read=False)
            path = self.owner.logs_dir.parent/f'midpoint-prefix-{role}.json'
            path.write_text(json.dumps(record, ensure_ascii=False)+'\n')
            self.arrivals[role] = dict(spent=spent, used=actor.returned_budget.used,
                                       arrival_monotonic=now, prefix_path=str(path))
            self.owner.collection['midpoint_arrivals'] = copy.deepcopy(self.arrivals)
            if len(self.arrivals)==2 and self.error is None:
                remaining = self.b0-sum(r['spent'] for r in self.arrivals.values())
                now = time.monotonic()
                if remaining <= 0 or any(now >= a._sampling_deadline for a in self.actors):
                    raise TotalDecodeExhausted('No positive common midpoint continuation resources')
                for branch in self.actors:
                    branch.returned_budget.limit = branch.returned_budget.used+remaining
                self.committed = True
                self.owner.collection.update(midpoint_status='committed',
                    midpoint_common_remaining_tokens=remaining,
                    midpoint_commit_monotonic=now,
                    midpoint_common_absolute_deadline=self.owner._sampling_deadline,
                    midpoint_common_remaining_seconds=max(0., self.owner._sampling_deadline-now),
                    midpoint_branch_resource_states=[dict(used=a.returned_budget.used,
                        limit=a.returned_budget.limit, remaining=remaining) for a in self.actors],
                    midpoint_all_owned_containers_paused_at_commit=True,
                    midpoint_selected_tail_decode_ceiling=self.owner._head_barrier.original_limit)
                self.event.set()
            self.owner._collection_save()
            if not self.event.is_set():
                await asyncio.wait_for(self.event.wait(), max(0., actor._sampling_deadline-time.monotonic()))
            if self.error is not None:
                raise TotalDecodeExhausted('midpoint_pair_missing: '+self.error)
            return response
        except BaseException as error:
            self.fail(role, error)
            raise
        finally:
            if pause_task is not None:
                restore = asyncio.create_task(self._settle_pause_and_resume(role, container, pause_task))
                canceled_during_restore = False
                while not restore.done():
                    try:
                        await asyncio.shield(restore)
                    except asyncio.CancelledError:
                        canceled_during_restore = True
                restore.result()
                if canceled_during_restore:
                    self.error = f'branch{role}: canceled during native restoration'
                    self.owner.collection.update(midpoint_status='invalid_after_commit' if self.committed else 'missing',
                        midpoint_canceled_during_restoration=True, fit_allowed=False)
                    self.owner._collection_save()
                    raise asyncio.CancelledError


class PairedMidpointBarrierCollector(PairedHeadBarrierCollector):
    def __init__(self, *args, midpoint_barrier_enabled=False, **kwargs):
        self._midpoint_barrier_enabled = midpoint_barrier_enabled
        self._midpoint_barrier = None
        if midpoint_barrier_enabled and not kwargs.get('head_barrier_enabled'):
            raise ValueError('Midpoint collection requires the initial paid-head barrier')
        super().__init__(*args, **kwargs)

    def _configure_collection_pair(self, worker):
        super()._configure_collection_pair(worker)
        if self._midpoint_barrier_enabled:
            MidpointBarrier(self, worker)

    async def _select_action_response(self, state, chat, prompt, response, pending):
        if self._head_barrier is not None and self._head_role not in self._head_barrier.heads:
            response = await self._head_barrier.arrive(self._head_role, response)
        mid = self._midpoint_barrier
        if mid is not None:
            mid.initialize()
            if mid.error is not None:
                raise TotalDecodeExhausted('midpoint_pair_missing: '+mid.error)
            actions, _ = action_counts(state.turns)
            if not mid.committed and actions==4:
                response = await mid.arrive(self._head_role, state, chat, prompt, response, pending)
        if getattr(self, '_pre_tool_value_telemetry_enabled', False):
            self._record_pre_tool_value_prefix(state, chat, prompt, response, pending)
        return response

    async def _extend_exact_state(self, *args, **kwargs):
        try:
            result = await super()._extend_exact_state(*args, **kwargs)
            mid = self._midpoint_barrier
            if mid is not None and not mid.committed and result.turns and result.turns[-1].terminal:
                mid.fail(self._head_role, TotalDecodeExhausted('Native terminal before the declared midpoint'))
            return result
        except BaseException as error:
            if self._midpoint_barrier is not None:
                self._midpoint_barrier.fail(self._head_role, error)
            raise

    async def _continue_secondary(self, *args, **kwargs):
        try:
            return await super()._continue_secondary(*args, **kwargs)
        finally:
            if self._midpoint_barrier is not None and not self._midpoint_barrier.committed:
                self._midpoint_barrier.fail(1, TotalDecodeExhausted('Secondary stopped before midpoint commit'))

    async def _promote(self, *args, **kwargs):
        # The parent awaits the secondary. Release a midpoint waiter first if
        # the primary ended outside _extend_exact_state (e.g. setup/deadline).
        if self._midpoint_barrier is not None and not self._midpoint_barrier.committed:
            self._midpoint_barrier.fail(0, TotalDecodeExhausted('Primary stopped before midpoint commit'))
        return await super()._promote(*args, **kwargs)
