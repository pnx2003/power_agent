"""Unlaunched two-native-state first-action lookahead; one selected tail.

Independent from every live R26 source. Scoring is injected, with no weights,
labels or official tests read by this module.
"""
from __future__ import annotations

import asyncio
import copy
import inspect
import math

from power_agent.artifact_mcmc_power import ArtifactMCMCPower, ArtifactCheckpoint
from power_agent.practical_experience_mh import PracticalExperienceMH
from research.agents.public_prefix_branch_smc_20260830 import _clone_chat
from scripts.prototype_round25_same_slot_single_tail import (
    SameSlotSingleTailPrototype, NativePaidBudget, PaidLedger, PREFIX_FIELDS,
    _HeadGate, HeadNotSelected, InitialHeadMissing, ScorerResult,
)


class FeedbackHeadGuide(PracticalExperienceMH):
    def arm_initial_head(self, owner, role, ledger):
        self._head_coordinator, self._head_role = owner, role
        self._initial_head_pending = True
        self._initial_feedback_pending = True
        self.returned_budget = NativePaidBudget(self.returned_budget, ledger, role)
        self._llm.returned_budget = self.returned_budget

    async def _select_action_response(self, state, chat, prompt, response, pending):
        if self._initial_head_pending:
            self._first_public_raw_head = dict(role=self._head_role,response=response,
                prompt=prompt,root_messages=copy.deepcopy(chat.messages))
        return response

    def _turn_from_response(self, response, prompt, seed):
        if self._initial_head_pending:
            if (response.extra or {}).get('generation_status') != 'complete':
                raise InitialHeadMissing('first_response_not_complete')
            turn = super()._turn_from_response(response,prompt,seed)
            # Do not replace the paid first response with a later valid retry.
            # This prototype admits executable first responses only; observed
            # format rejections in the public source remain a distinct stratum.
            if turn.feedback and 'ERROR:' in turn.feedback:
                raise InitialHeadMissing('first_response_parser_rejected_no_tool_execution')
            self._initial_head_pending = False
            return turn
        return super()._turn_from_response(response,prompt,seed)

    async def _advance_turn_in_branch(self, turn, session, pending, **kwargs):
        result = await super()._advance_turn_in_branch(turn,session,pending,**kwargs)
        if not self._initial_feedback_pending:
            return result
        owner,role = self._head_coordinator,self._head_role
        observation_prompt,new_pending,terminal = result
        # Publish actual completed execution before the coordinator can be
        # cancelled at the barrier. The native caller commits its own local
        # state after this callback returns, so this does not append twice.
        self._retain(list(self._retained.turns)+[turn],
            list(self._retained_checkpoints)+[ArtifactCheckpoint(
                None,self._retained_checkpoints[-1].cwd,turn.sample_id)],role)
        self._incumbent_dirty = False
        self._incumbent_phase = 'idle'
        self._initial_feedback_pending = False
        # No new model request has occurred after this real first action. Pause
        # its live container rather than pretending a filesystem image restores
        # a running process, shell variables or terminal read cursor.
        self._first_pause_task = asyncio.create_task(owner._environment._pause_branch_parent(
            owner._branches.branch_containers[role]))
        await asyncio.shield(self._first_pause_task)
        captured = dict(self._first_public_raw_head,
            paid_returned_tokens=owner._paid_ledger.heads[role],
            first_turn=turn,observation=turn.observation,
            terminal_output=turn.terminal_output,pending_completion_after=new_pending,
            terminal=terminal,timeout_occurred=turn.timeout_occurred,
            session=session,branch_index=role,
            captured_monotonic=owner._clock(),native_container_paused=True)
        owner._gate.heads[role] = captured
        owner.prototype_record.setdefault('K1_arrivals',{})[str(role)] = dict(
            branch_index=role,captured_monotonic=captured['captured_monotonic'],
            paid_returned_tokens=captured['paid_returned_tokens'],
            observation=captured['observation'],terminal_output=captured['terminal_output'],
            pending_completion_after=new_pending,terminal=terminal,
            timeout_occurred=turn.timeout_occurred,native_container_paused=True)
        if len(owner._gate.heads)==2:
            owner._gate.ready.set()
        selected = await owner._gate.choice
        if role != selected:
            raise HeadNotSelected(role)
        await owner._environment._unpause_branch_parent(owner._branches.branch_containers[role])
        return observation_prompt,new_pending,terminal


class FeedbackSingleTailPrototype(SameSlotSingleTailPrototype):
    def __init__(self,*args,prototype_mode='barker_kappa1',**kwargs):
        if prototype_mode not in ('barker_kappa1','argmax','full_guide'):
            raise ValueError('Unknown first-feedback selector')
        super().__init__(*args,prototype_mode=('mh_kappa1' if prototype_mode=='barker_kappa1' else prototype_mode),**kwargs)
        self._prototype_mode = prototype_mode
        self.prototype_record.update(mode=prototype_mode,selection_boundary='real_first_action_feedback',
            native_proof_passed=False,actor_admitted=False)

    def _make_head_helper(self,role):
        kwargs = dict(self._prototype_kwargs)
        kwargs['logs_dir'] = self.logs_dir/('K1-head-'+str(role))
        kwargs['logs_dir'].mkdir(exist_ok=True,parents=True)
        helper = FeedbackHeadGuide(*self._prototype_args,**kwargs)
        helper._environment,helper._branches = self._environment,self._branches
        for name in PREFIX_FIELDS:
            if hasattr(self,name):setattr(helper,name,copy.deepcopy(getattr(self,name)))
        helper._rng.setstate(self._rng.getstate())
        helper._sampling_seed = (self._sampling_seed+role*104729)%(2**31-1)
        helper._llm.configure_experience(self._llm.experience_guide,self._fixed_alpha,self._experience_beta)
        helper.returned_budget.used = self.returned_budget.used
        helper._retain(list(self._retained.turns),list(self._retained_checkpoints),role)
        helper.arm_initial_head(self,role,self._paid_ledger)
        return helper

    async def _choose(self):
        barrier=dict(original_token_limit=self._paid_ledger.limit,
            prefix_used_tokens=self._paid_ledger.prefix,
            common_remaining_tokens=self._paid_ledger.limit-self._paid_ledger.used,
            common_remaining_seconds=max(0.,self._sampling_deadline-self._clock()),
            head_cap=self._paid_ledger.head_cap,absolute_deadline=self._sampling_deadline,
            boundary='actual_first_action_feedback_both_live_states_paused')
        result=self._injected_scorer(self._gate.heads[0],self._gate.heads[1],barrier)
        if inspect.isawaitable(result):result=await result
        if not isinstance(result,ScorerResult):result=ScorerResult(float(result))
        if not math.isfinite(result.score):raise ValueError('Nonfinite injected feedback score')
        self._paid_ledger.charge(result.returned_tokens,scorer=True)
        if self._prototype_mode=='argmax':
            chosen=int(result.score>0)
            kernel=dict(kind='argmax',score=result.score)
        else:
            # Stable sigmoid; exactly the two-index always-other Barker kernel.
            p1=(1/(1+math.exp(-result.score)) if result.score>=0 else
                math.exp(result.score)/(1+math.exp(result.score)))
            uniform=self._selection_rng.random()
            chosen=int(uniform<p1)
            kernel=dict(kind='two_index_Barker_categorical',kappa=1,
                score=result.score,probability_role1=p1,uniform=uniform)
        self._paid_ledger.selected=chosen
        remaining=self._paid_ledger.limit-self._paid_ledger.used
        self._prototype_workers[chosen].returned_budget.select(remaining)
        self.prototype_record.update(selection=kernel,selected_role=chosen,
            barrier_before_scorer=barrier,remaining_tokens_at_selection=remaining)
        self._gate.choice.set_result(chosen)
        return chosen

    async def _search_saved(self,branches,root_chat,root_prompt,hostname,session,responses):
        if self._prototype_mode=='full_guide':
            return await super()._search_saved(branches,root_chat,root_prompt,hostname,session,responses)
        if self._retained.turns or self._retained_index!=0:
            raise ValueError('First-feedback prototype requires the original empty slot0 prefix')
        self._scorer_initial_context=dict(root_messages=copy.deepcopy(root_chat.messages),root_prompt=copy.deepcopy(root_prompt))
        self._paid_ledger=PaidLedger(self.returned_budget.limit,self.returned_budget.used,self._scorer_token_reserve)
        self._gate=_HeadGate()
        self._prototype_workers=[self._make_head_helper(role)for role in (0,1)]
        # Slot0 is already open. Open slot1 once, keeping original profiles;
        # bypass the old pre-tool prototype's deliberate slot0-only guard.
        other_session=await self._run_with_sampling_budget(
            ArtifactMCMCPower._open_session(self,branches,1,self._retained_checkpoints[0].cwd),
            'K1_second_native_session_bootstrap')
        chats=[_clone_chat(root_chat)for _ in (0,1)]
        for chat,helper in zip(chats,self._prototype_workers):chat._model=helper._llm
        tasks=[asyncio.create_task(helper._search_saved(branches,chat,root_prompt,hostname,own_session,responses))
            for helper,chat,own_session in zip(self._prototype_workers,chats,(session,other_session))]
        ready=asyncio.create_task(self._gate.ready.wait())
        try:
            await asyncio.wait([ready,*tasks],return_when=asyncio.FIRST_COMPLETED)
            if not self._gate.ready.is_set():
                failed=next(task for task in tasks if task.done())
                error=failed.exception()
                raise error or InitialHeadMissing('worker_finished_without_first_feedback')
            chosen=await self._run_with_sampling_budget(self._choose(),'K1_feedback_selection')
            await tasks[chosen]
        finally:
            for task in [ready,*tasks]:
                if not task.done():task.cancel()
            await asyncio.gather(ready,*tasks,return_exceptions=True)
            # The SDK pause may run in an owned thread after coroutine
            # cancellation. Settle it before unpause/publication, so a late
            # pause cannot undo the selected state's restoration.
            pauses=[worker._first_pause_task for worker in self._prototype_workers
                if hasattr(worker,'_first_pause_task')]
            if pauses:
                pause_results=await asyncio.gather(*pauses,return_exceptions=True)
                self.prototype_record['K1_pause_errors']=[dict(type=type(error).__name__,message=str(error))
                    for error in pause_results if isinstance(error,BaseException)]
            self._record_all_worker_compute()
            chosen=self._paid_ledger.selected
            if chosen is None:
                # Both paid heads may have executed before an incomplete peer
                # or selection failure. Preserve the original primary live
                # state for the native parent's publication, without another
                # model call or silently publishing the untouched root.
                chosen=0
                self._paid_ledger.selected=chosen
                self._prototype_workers[chosen].returned_budget.select(
                    self._paid_ledger.limit-self._paid_ledger.used)
                self.prototype_record.update(pair_missing=True,
                    missing_first_feedback_no_quality_label=True,
                    fallback=dict(role=0,kind='original_primary_live_state_no_extra_tail',
                        actual_first_feedback_captured=0 in self._gate.heads))
            if chosen is not None:
                selected=tasks[chosen]
                error=asyncio.CancelledError()if selected.cancelled()else selected.exception()
                if error is not None:self._publish_first_interrupted_action(self._prototype_workers[chosen],error)
                await self._environment._unpause_branch_parent(branches.branch_containers[chosen])
                self._adopt_helper(self._prototype_workers[chosen])
            if not self._gate.choice.done():self._gate.choice.cancel()
