"""Single-live-environment agent with bounded independent action-response MH.

The uncensored conditional kernel preserves q(y) exp(lambda*v(y)) inside a
fixed short/valid-action domain and leaves its complement unchanged. It need
not mix across those domains. Deadlines and native numerical variability are
practical approximations; no global trajectory-posterior claim is made.
"""
import asyncio
import json
import math
import time
from types import SimpleNamespace

import httpx

from power_agent.value_guided_experience_mh import ValueGuidedExperienceMH


def action_value_prompt(task, guide, turns, commands, complete, resources=None,future_policy=None):
    observed = [dict(commands=[c.keystrokes for c in turn.commands],
                     observation=turn.terminal_output[-3000:],
                     declared_complete=turn.complete) for turn in turns[-5:]]
    payload = dict(task=task, frozen_training_experience=guide,
        recent_public_interactions=observed,
        resources_frozen_before_candidate_generation=resources,
        future_continuation_policy=future_policy,
        proposed_unexecuted_action=dict(commands=[dict(keystrokes=c.keystrokes,
            duration=c.duration_sec) for c in commands],task_complete=complete))
    return ('<|im_start|>system\nEstimate the probability that this terminal agent '
        'will satisfy ALL original task requirements if it executes the proposed '
        'next action and then continues. Judge the action against actual observed '
        'state and the exact requested interfaces, semantics and performance. '
        'The proposed commands have NOT run. Do not treat them or a completion '
        'claim as verified results. A useful inspection or repair can improve '
        'future success while work is unfinished. A completion action needs '
        'observed evidence for the full contract. Choose A for likely eventual '
        'success, B for likely failure. Output only A or B.\n<|im_end|>\n'
        '<|im_start|>user\n'+json.dumps(payload,ensure_ascii=False)+
        '\n<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n\n')


def acceptance_log_ratio(current_value, proposed_value, reward_lambda):
    # Both eligible complete responses have the same q probability whether
    # drawn with the long actor cap or the shorter proposal cap.
    return reward_lambda*(proposed_value-current_value)


class ActionBoundaryValueMH(ValueGuidedExperienceMH):
    def __init__(self, *args, action_proposal_tokens=8192,
                 action_proposal_timeout_sec=60., action_score_timeout_sec=15.,
                 **kwargs):
        self._action_proposal_tokens=int(action_proposal_tokens)
        self._action_proposal_timeout_sec=float(action_proposal_timeout_sec)
        self._action_score_timeout_sec=float(action_score_timeout_sec)
        if min(self._action_proposal_tokens,self._action_proposal_timeout_sec,
               self._action_score_timeout_sec)<=0:
            raise ValueError('action proposal limits must be positive')
        kwargs.update(sampling_mode='guide',public_value_enabled=True,
                      public_value_score_backend='next_token_ids')
        super().__init__(*args,**kwargs)
        self._action_generation_serial=0
        self._action_domain_limit=0
        self._action_attempts=self._action_accepts=0
        self._action_invalid=self._action_timeouts=0
        self._action_frozen_resources={}
        self._action_overhead_tokens=2

    @classmethod
    def name(cls):
        return 'experience-action-boundary-value-mh'

    def version(self):
        return '2026.10.11-research-action-boundary-mh1'

    def _sampling_target(self):
        return 'fixed-prefix short-valid-action kernel for q_memory * exp(lambda * public_action_value); protected complement'

    def _prepare_action_generation(self,state,model,pending):
        # Freeze support and gate BEFORE observing this response. No retry
        # consumes the same boundary's budget without re-entering this hook.
        self._action_generation_serial+=1
        available=self.returned_budget.limit-self.returned_budget.used
        proposal_credit=self._decode_ledger.remaining()
        limits=[self._action_proposal_tokens,
                (available-self._mh_finishing_reserve_tokens-getattr(self,'_action_overhead_tokens',2))//2]
        if proposal_credit is not None:
            limits.append(proposal_credit)
        limit=max(0,min(limits))
        time_left=self._sampling_deadline-time.monotonic()
        gate=(not pending and self._proposal_spent_sec<self._proposal_budget_sec()
              and time_left>self._action_proposal_timeout_sec+self._action_score_timeout_sec)
        self._action_domain_limit=limit if gate else 0
        self._action_frozen_resources=dict(returned_output_tokens_left=available,
            optional_output_tokens_left=proposal_credit,seconds_left=time_left,
            proposal_reply_cap=self._action_domain_limit)
        self._event('action_boundary_domain_frozen',serial=self._action_generation_serial,
                    maximum_eligible_response_tokens=self._action_domain_limit,
                    total_output_before_response=available,
                    proposal_output_credit=proposal_credit,
                    support_frozen_before_response=True)

    def _eligible_action(self,response):
        if ((response.extra or {}).get('generation_status')!='complete'
                or len(response.completion_token_ids or [])>self._action_domain_limit):
            return None
        commands,complete,feedback,analysis,plan=self._parse(response)
        if feedback.startswith('ERROR:'):
            return None
        # Poll/invalid/long responses are protected on BOTH sides of the kernel.
        meaningful=any(c.keystrokes.strip() for c in commands)
        return (commands,complete) if meaningful or complete else None

    def _value_prompt(self,state):
        return action_value_prompt(self._task_instruction,self._llm.experience_guide,
                                   state.turns,state.commands,state.complete,
                                   self._action_frozen_resources)

    async def _generate_action_candidate(self,chat,prompt,seed,current=None):
        return await chat._model.continue_action_response(
            prompt=prompt,message_history=chat.messages,prefix_token_ids=[],
            prefix_base_logprobs=[],prefix_proposal_logprobs=[],
            prefix_target_logprobs=[],max_new_tokens=self._action_domain_limit,
            sampling_temperature=1.,seed=seed)

    def _candidate_output_tokens(self,response):
        return len(response.completion_token_ids or [])

    async def _prepare_action_density(self,chat,prompt,current,proposed):
        pass

    async def _prepare_action_comparison(self,chat,prompt,current,proposed,states):
        await self._prepare_action_density(chat,prompt,current,proposed)
        await self._prepare_exact_comparison(*states)
        return True

    def _action_value_state(self,state,chat,prompt,response,action):
        return SimpleNamespace(turns=state.turns,commands=action[0],complete=action[1])

    def _action_comparison_values(self, states):
        return [self._public_values[self._value_prompt(s)] for s in states]

    def _action_log_ratio(self,current,proposed,values):
        return acceptance_log_ratio(*values,self._public_value_lambda)

    async def _select_action_response(self,state,chat,prompt,current,pending):
        current_action=self._eligible_action(current)
        if current_action is None:
            self._event('action_boundary_protected',reason='outside_frozen_action_domain',
                        response_tokens=len(current.completion_token_ids or []))
            return current
        started=time.monotonic()
        wall_credit=self._proposal_budget_sec()-self._proposal_spent_sec
        deadline=self._sampling_deadline-time.monotonic()
        timeout=min(self._action_proposal_timeout_sec,wall_credit,
                    deadline-self._action_score_timeout_sec)
        if timeout<=0:
            self._event('action_boundary_protected',reason='wall_budget_consumed_by_primary')
            return current
        self._action_attempts+=1
        seed=(self._sampling_seed+self._action_generation_serial*1009+17)%(2**31-1)
        try:
            async with asyncio.timeout(timeout):
                proposed=await self._generate_action_candidate(chat,prompt,seed,current)
        except (TimeoutError,httpx.HTTPError) as error:
            self._action_timeouts+=1
            self._event('action_boundary_proposal_failed',reason=type(error).__name__,
                        unreturned_usage_unknown=True,live_environment_preserved=True)
            return current
        finally:
            self._proposal_spent_sec+=time.monotonic()-started
        # DiagnosticExperienceLLM has already charged every returned token.
        self._aux_responses.append(proposed)
        output=self._candidate_output_tokens(proposed)
        self._decode_ledger.charge(output,False)
        proposed_action=self._eligible_action(proposed)
        if proposed_action is None:
            self._action_invalid+=1
            self._event('action_boundary_proposal_rejected',reason='outside_frozen_action_domain',
                        output_tokens=output,critic_called=False)
            return current
        states=[self._action_value_state(state,chat,prompt,r,a)
                for r,a in [(current,current_action),(proposed,proposed_action)]]
        density_before=getattr(self,'_density_requests',0)
        try:
            async with asyncio.timeout(min(self._action_score_timeout_sec,
                                           self._sampling_deadline-time.monotonic())):
                comparison_ready=await self._prepare_action_comparison(chat,prompt,current,proposed,states)
        except (TimeoutError,httpx.HTTPError) as error:
            self._event('action_boundary_score_failed',reason=type(error).__name__,
                        live_environment_preserved=True,unreturned_usage_unknown=True)
            return current
        if not comparison_ready:
            values=self._action_comparison_values(states)
            self._event('action_boundary_proposal',accepted=False,
                current_value=values[0],proposed_value=values[1],
                reward_lambda=self._public_value_lambda,
                log_acceptance_ratio=self._delayed_stage1_log_ratio,
                log_uniform=self._delayed_stage1_log_uniform,
                rejected_at_stage=1,proposal_seed=seed,
                current_tokens=len(current.completion_token_ids or []),
                proposed_tokens=output,proposal_wall_seconds=time.monotonic()-started,
                candidate_tools_executed=0,
                model_rescore_requests=getattr(self,'_density_requests',0)-density_before,
                maximum_eligible_response_tokens=self._action_domain_limit)
            return current
        values=self._action_comparison_values(states)
        ratio=self._action_log_ratio(current,proposed,values)
        log_uniform=math.log(max(self._rng.random(),1e-300))
        accepted=log_uniform<min(0.,ratio)
        self._action_accepts+=accepted
        self._event('action_boundary_proposal',accepted=accepted,
                    current_value=values[0],proposed_value=values[1],
                    reward_lambda=self._public_value_lambda,log_acceptance_ratio=ratio,
                    log_uniform=log_uniform,proposal_seed=seed,
                    current_tokens=len(current.completion_token_ids or []),
                    proposed_tokens=output,proposal_wall_seconds=time.monotonic()-started,
                    candidate_tools_executed=0,
                    model_rescore_requests=getattr(self,'_density_requests',0)-density_before,
                    maximum_eligible_response_tokens=self._action_domain_limit)
        return proposed if accepted else current

    async def run(self,instruction,environment,context):
        try:
            return await super().run(instruction,environment,context)
        finally:
            details=dict(attempts=self._action_attempts,accepted=self._action_accepts,
                invalid_proposals=self._action_invalid,timeouts=self._action_timeouts,
                candidate_tools_executed=0,proposal_environment_forks=0,
                per_action_snapshots=0,initial_root_snapshot=True,
                exact_global_sample_claim=False,target=self._sampling_target(),
                returned_output_tokens=self.returned_budget.used,
                generation_ledger=self._decode_ledger.summary())
            context.metadata['research_action_boundary_mh']=details
            self._event('action_boundary_summary',**details)
