"""One local-potential action update after three retained native public turns.

No candidate tool runs, environment fork, prefix redraw or budget reset occurs.
The ideal conditional MH claim requires the short-cap proposal to retain the
original q token/stop law on the frozen valid/complete domain. A single update,
deadline censoring and finite continuation budget do not prove agent gains.
"""
import asyncio
from dataclasses import dataclass
import inspect
import json
import math
import time

import httpx

from power_agent.action_boundary_value_mh import ActionBoundaryValueMH
from scripts.tmax_source_ratio_public_renderer import native_head
from scripts.prototype_round25_same_slot_single_tail import SameSlotSingleTailPrototype


@dataclass(frozen=True)
class LocalActionPotentials:
    primary: float
    proposal: float


class SharedPrefixLatePreActionMH(ActionBoundaryValueMH):
    # Reuse exactly the original full-guide administrative clock and physical
    # slot profiling methods. None of its two-head selection methods run.
    _sampling_deadline=SameSlotSingleTailPrototype._sampling_deadline
    _sample_cumulative=SameSlotSingleTailPrototype._sample_cumulative
    _profile_both_child_slots=SameSlotSingleTailPrototype._profile_both_child_slots

    def __init__(self, *args, injected_scorer=None, selection_rng=None, action_proposal_tokens=2048,
                 action_proposal_timeout_sec=60., action_score_timeout_sec=15.,
                 **kwargs):
        self._late_scorer=injected_scorer
        self._late_selection_rng=selection_rng
        self._late_consumed=False
        self._late_armed=False
        self._late_score_seconds=0.
        self._late_scores=None
        self._late_scorer_error=None
        self._late_history_count=3
        self._protocol_deadline=None
        self._protocol_seconds=510.
        self._clock=time.monotonic
        self.prototype_record=dict(mode='shared_prefix_late_preaction',initial_head_selection=False)
        kwargs.update(public_value_lambda=1.,sampling_mode='guide',
            sampling_budget_sec=600.,sampling_boundary_reserve_sec=90.,
            incumbent_generation_attempts=1,mh_timeout_retries=0)
        kwargs['mh_finishing_reserve_tokens']=1024
        super().__init__(*args, action_proposal_tokens=action_proposal_tokens,
            action_proposal_timeout_sec=action_proposal_timeout_sec,
            action_score_timeout_sec=action_score_timeout_sec,**kwargs)
        # Parent construction selects a legacy backend; all its scoring hooks
        # are disabled/overridden here, not merely renamed in logs.
        self._public_value_enabled=False
        self._public_value_score_backend='injected_local_preaction_potential'
        self._action_overhead_tokens=0

    async def _run_native_sample_cumulative(self,root_prompt,chat):
        return await super()._sample_cumulative(root_prompt,chat)

    async def _open_session(self,branches,index,cwd):
        if index!=0:
            raise RuntimeError('Same-slot prototype never opens another task session')
        await self._run_with_sampling_budget(
            self._profile_both_child_slots(branches),'prototype_common_profile_bootstrap')
        return await self._run_with_sampling_budget(
            super()._open_session(branches,index,cwd),'prototype_common_session_bootstrap')

    @classmethod
    def name(cls):return 'shared-prefix-late-preaction-local-mh'

    def version(self):return '2026.10.12-round31-late-preaction-once'

    def _sampling_target(self):
        return 'One q-memory independent MH step tilted by fixed local potential, only in a frozen short valid fourth-response domain'

    def _prepare_action_generation(self,state,model,pending):
        self._action_generation_serial+=1
        available=self.returned_budget.limit-self.returned_budget.used
        credit=self._decode_ledger.remaining()
        limits=[self._action_proposal_tokens,
            max(0,(available-self._mh_finishing_reserve_tokens)//2)]
        if credit is not None:limits.append(credit)
        wall_left=self._sampling_deadline-time.monotonic()
        wall_budget=self._proposal_budget_sec()
        wall_available=wall_budget is None or self._proposal_spent_sec<wall_budget
        terminal=bool(state.turns and state.turns[-1].terminal)
        gate=(len(state.turns)==self._late_history_count and not self._late_consumed
            and not pending and not terminal and wall_available
            and wall_left>self._action_proposal_timeout_sec+self._action_score_timeout_sec)
        self._late_armed=gate
        self._action_domain_limit=max(0,min(limits)) if gate else 0
        self._action_frozen_resources=dict(returned_output_tokens_left=available,
            optional_output_tokens_left=credit,seconds_left=wall_left,
            proposal_reply_cap=self._action_domain_limit,
            retained_native_public_turns=len(state.turns),
            absolute_sampling_deadline=self._sampling_deadline)
        self._event('late_preaction_domain_frozen',serial=self._action_generation_serial,
            observed_native_turns=len(state.turns),enabled=gate,
            maximum_eligible_response_tokens=self._action_domain_limit,
            support_frozen_before_primary=True,selected_boundary_once=True,
            clock_and_total_tokens_not_reset=True)

    async def _prepare_exact_comparison(self,current,proposed):
        # No legacy value A/B or token_ids_logprob backend may execute.
        return None

    async def _generate_action_candidate(self,chat,prompt,seed,current=None):
        # The original frozen v2 parent keeps this call inline. Define it here
        # so the adapter does not depend on newer workspace-parent helpers.
        return await chat._model.continue_action_response(
            prompt=prompt,message_history=chat.messages,prefix_token_ids=[],
            prefix_base_logprobs=[],prefix_proposal_logprobs=[],
            prefix_target_logprobs=[],max_new_tokens=self._action_domain_limit,
            sampling_temperature=1.,seed=seed)

    def _candidate_output_tokens(self,response):
        return len(response.completion_token_ids or [])

    def _action_value_state(self,state,chat,prompt,response,action):
        return dict(response=response,commands=action[0],complete=action[1])

    async def _prepare_action_comparison(self,chat,prompt,current,proposed,states):
        if self._late_scorer is None:
            raise RuntimeError('No injected local pre-action scorer is configured')
        context=self._late_current_state
        history=[dict(commands=[dict(keystrokes=c.keystrokes,duration_sec=c.duration_sec)
                for c in t.commands],observation=t.observation,
                terminal_output=t.terminal_output,task_complete=t.complete,
                pending_completion_after=t.pending_completion_after,
                terminal=t.terminal,timeout_occurred=t.timeout_occurred)
            for t in context.turns]
        def head(response,commands):
            parsed=dict(commands=[dict(keystrokes=c.keystrokes,duration_sec=c.duration_sec)for c in commands])
            return native_head(response,parsed)
        rendered_history=[dict(
            assistant_raw=json.dumps(head(t.response,t.commands),ensure_ascii=False,sort_keys=True),
            feedback_raw=json.dumps(dict(content=t.observation,
                feedback_role='native_terminal_batch_observation',
                terminal_output=t.terminal_output,pending_completion_after=t.pending_completion_after,
                terminal=t.terminal,timeout_occurred=t.timeout_occurred),ensure_ascii=False,sort_keys=True))
            for t in context.turns]
        payload=dict(instruction=self._task_instruction,
            frozen_training_experience=self._llm.experience_guide,
            native_public_history=history,
            public_history_for_renderer=rendered_history,
            candidates=[dict(content=s['response'].content,
                reasoning_content=s['response'].reasoning_content or '',
                canonical_head=head(s['response'],s['commands']),
                commands=[dict(keystrokes=c.keystrokes,duration_sec=c.duration_sec)for c in s['commands']],
                task_complete=s['complete'])for s in states],
            tools_executed_for_candidates=0,
            semantics='Native terminal-keystroke batches, not relabeled teacher persistent-bash calls')
        started=time.monotonic()
        try:
            result=self._late_scorer(payload)
            if inspect.isawaitable(result):result=await result
        finally:
            elapsed=time.monotonic()-started
            self._late_score_seconds+=elapsed
            self._proposal_spent_sec+=elapsed
        if not isinstance(result,LocalActionPotentials):
            raise TypeError('Injected scorer must return two local potentials, not an API value response')
        values=(float(result.primary),float(result.proposal))
        if not all(math.isfinite(v)for v in values):raise ValueError('Nonfinite local pre-action potentials')
        self._late_scores=values
        return True

    def _action_comparison_values(self,states):return self._late_scores

    def _action_log_ratio(self,current,proposed,values):return values[1]-values[0]

    async def _select_action_response(self,state,chat,prompt,current,pending):
        if not self._late_armed or self._late_consumed or len(state.turns)!=3:
            return current
        # Consume the fourth-response opportunity even if it is outside domain;
        # later responses must not replace an invalid/long original boundary.
        self._late_consumed=True
        action=self._eligible_action(current)
        if action is None:
            self._event('late_preaction_protected',reason='primary_outside_frozen_domain',
                response_tokens=len(current.completion_token_ids or []),proposal_calls=0)
            return current
        started=time.monotonic();wall_budget=self._proposal_budget_sec()
        wall_credit=float('inf') if wall_budget is None else wall_budget-self._proposal_spent_sec
        timeout=min(self._action_proposal_timeout_sec,wall_credit,
            self._sampling_deadline-time.monotonic()-self._action_score_timeout_sec)
        if timeout<=0:
            self._event('late_preaction_censored',reason='primary_consumed_time',exact_kernel_claim=False)
            return current
        self._action_attempts+=1
        seed=(self._sampling_seed+self._action_generation_serial*1009+17)%(2**31-1)
        try:
            async with asyncio.timeout(timeout):
                proposed=await self._generate_action_candidate(chat,prompt,seed,current)
        except (TimeoutError,httpx.HTTPError)as error:
            self._action_timeouts+=1
            self._event('late_preaction_censored',reason=type(error).__name__,
                unreturned_usage_unknown=True,proposal_retry=False,exact_kernel_claim=False)
            return current
        finally:
            self._proposal_spent_sec+=time.monotonic()-started
        # Actual DiagnosticExperienceLLM charged returned_budget already.
        # This second ledger records where both paid responses came from.
        self._aux_responses.append(proposed)
        output=self._candidate_output_tokens(proposed)
        self._decode_ledger.charge(output,False)
        proposal_action=self._eligible_action(proposed)
        if proposal_action is None:
            self._action_invalid+=1
            self._event('late_preaction_self_transition',reason='proposal_outside_frozen_domain',
                returned_proposal_tokens=output,scorer_called=False,proposal_retry=False)
            return current
        self._late_current_state=state
        states=[self._action_value_state(state,chat,prompt,r,a)
            for r,a in ((current,action),(proposed,proposal_action))]
        try:
            async with asyncio.timeout(max(0.,min(self._action_score_timeout_sec,
                    self._sampling_deadline-time.monotonic()))):
                await self._prepare_action_comparison(chat,prompt,current,proposed,states)
        except Exception as error:
            self._late_scorer_error=dict(type=type(error).__name__,message=str(error))
            self._event('late_preaction_local_scorer_error',**self._late_scorer_error,
                original_response_preserved=True,proposal_retry=False,exact_kernel_claim=False)
            return current
        values=self._action_comparison_values(states)
        ratio=self._action_log_ratio(current,proposed,values)
        acceptance_rng=self._late_selection_rng if self._late_selection_rng is not None else self._rng
        log_uniform=math.log(max(acceptance_rng.random(),1e-300))
        accepted=log_uniform<min(0.,ratio)
        self._action_accepts+=accepted
        proposed.extra=dict(proposed.extra or {},late_preaction_proposal_seed=seed)
        self._event('late_preaction_selection',accepted=accepted,local_potentials=list(values),
            kappa=1.,log_acceptance_ratio=ratio,log_uniform=log_uniform,
            primary_tokens=len(current.completion_token_ids or []),proposal_tokens=output,
            acceptance_rng_stream='separate_optional'if self._late_selection_rng is not None else'original_actor',
            proposal_seed=seed,candidate_tools_executed=0,
            original_q_independence_proposal=True,legacy_critic_backend_calls=0,
            maximum_eligible_response_tokens=self._action_domain_limit,
            conditional_density_claim='r/q constant on complete valid frozen domain required',
            elapsed_deadline_seconds=self._sampling_deadline-time.monotonic())
        return proposed if accepted else current

    def _turn_from_response(self,response,prompt,seed):
        actual_seed=(response.extra or {}).get('late_preaction_proposal_seed',seed)
        return super()._turn_from_response(response,prompt,actual_seed)

    async def run(self,instruction,environment,context):
        try:return await super().run(instruction,environment,context)
        finally:
            context.metadata['shared_prefix_late_preaction']=dict(
                target_turn=4,after_retained_native_public_turns=3,
                opportunity_consumed=self._late_consumed,attempts=self._action_attempts,
                accepted=self._action_accepts,returned_output_tokens=self.returned_budget.used,
                generation_ledger=self._decode_ledger.summary(),
                local_scorer_seconds=self._late_score_seconds,local_scorer_error=self._late_scorer_error,
                legacy_critic_backend_calls=0,candidate_tools_executed=0,
                prefix_resampled=False,proposal_environment_forks=0,
                new_filesystem_replay=False,clock_reset=False,
                exact_global_sample_or_task_gain_claim=False)
