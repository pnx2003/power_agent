"""Unlaunched R25 prototype: two native raw heads, one physical guide tail.

Load against the frozen action_boundary_v2 source. The scorer is injected;
this module neither loads learned weights nor reads labels. Production queues
and the frozen native implementation are untouched.
"""
from __future__ import annotations

import asyncio
import copy
import inspect
import json
import math
import random
import shlex
import time
from dataclasses import dataclass

from power_agent.artifact_mcmc_power import ArtifactCheckpoint
from power_agent.diagnostic_experience_power import TotalDecodeExhausted
from power_agent.practical_experience_mh import PracticalExperienceMH
from research.agents.public_prefix_branch_smc_20260830 import _clone_chat


class HeadNotSelected(Exception):
    """Local coordinator unwind; never a task outcome."""


class InitialHeadMissing(Exception):
    """No executable complete raw head was available under the fixed cap."""


@dataclass(frozen=True)
class ScorerResult:
    score: float
    returned_tokens: int = 0


class PaidLedger:
    def __init__(self, limit, prefix=0, scorer_reserve=0):
        self.limit, self.prefix = int(limit), int(prefix)
        self.scorer_reserve = int(scorer_reserve)
        self.used = self.prefix
        self.heads = [0, 0]
        self.scorer = self.tail = 0
        self.selected = None
        self.head_cap = min(8192, (self.limit-self.prefix-self.scorer_reserve)//2)
        if self.head_cap <= 0:
            raise TotalDecodeExhausted('initial_two_head_allowance')

    def allowance(self, requested):
        remaining = self.limit-self.used
        if remaining <= 0:
            raise TotalDecodeExhausted('shared_returned_decode_limit')
        return min(requested, remaining)

    def charge(self, tokens, role=None, head=False, scorer=False):
        if not isinstance(tokens, int) or tokens < 0:
            raise ValueError('Returned tokens must be nonnegative integers')
        if self.used+tokens > self.limit:
            raise RuntimeError('Shared returned-token limit exceeded')
        if scorer:
            if self.scorer+tokens > self.scorer_reserve:
                raise RuntimeError('Scorer exceeded its predeclared token reserve')
            self.scorer += tokens
        elif head:
            if self.heads[role]+tokens > self.head_cap:
                raise RuntimeError('Fixed paid head cap exceeded')
            self.heads[role] += tokens
        else:
            if role != self.selected:
                raise RuntimeError('Unselected controller attempted tail generation')
            self.tail += tokens
        self.used += tokens

    def record(self):
        assert self.used == self.prefix+sum(self.heads)+self.scorer+self.tail
        return dict(limit=self.limit, prefix=self.prefix, heads=list(self.heads),
                    scorer=self.scorer, selected_tail=self.tail, paid_total=self.used,
                    selected_role=self.selected, head_cap=self.head_cap)


class NativePaidBudget:
    """Own native counter plus persistent aggregate billing, with no resets."""
    def __init__(self, original, ledger, role):
        self.original, self.ledger, self.role = original, ledger, role
        self.head_active = True

    @property
    def used(self):
        return self.original.used

    @used.setter
    def used(self, value):
        self.original.used = value

    @property
    def limit(self):
        return self.original.limit

    @limit.setter
    def limit(self, value):
        self.original.limit = value

    def allowance(self, requested):
        own = self.original.allowance(requested)
        if self.head_active:
            credit = self.ledger.head_cap-self.ledger.heads[self.role]
            if credit <= 0:
                raise InitialHeadMissing('fixed_complete_head_decode_limit')
            own = min(own, credit)
        return self.ledger.allowance(own)

    def charge(self, tokens):
        self.ledger.charge(tokens, role=self.role, head=self.head_active)
        self.original.charge(tokens)

    def select(self, remaining):
        self.head_active = False
        self.limit = self.used+remaining


class _HeadGate:
    def __init__(self):
        self.ready = asyncio.Event()
        self.choice = asyncio.get_running_loop().create_future()
        self.heads = {}


class PrototypeHeadGuide(PracticalExperienceMH):
    def arm_initial_head(self, coordinator, role, ledger):
        self._head_coordinator, self._head_role = coordinator, role
        self._initial_head_pending = True
        self.returned_budget = NativePaidBudget(self.returned_budget, ledger, role)
        self._llm.returned_budget = self.returned_budget

    async def _select_action_response(self, state, chat, prompt, response, pending):
        if not self._initial_head_pending:
            return response
        owner, role = self._head_coordinator, self._head_role
        owner._gate.heads[role] = dict(role=role, response=response,
            paid_returned_tokens=owner._paid_ledger.heads[role],
            prompt=prompt, root_messages=copy.deepcopy(chat.messages),
            captured_monotonic=owner._clock())
        if len(owner._gate.heads) == 2:
            owner._gate.ready.set()
        selected = await owner._gate.choice
        if role != selected:
            raise HeadNotSelected(role)
        return response

    def _turn_from_response(self, response, prompt, seed):
        if self._initial_head_pending:
            owner = self._head_coordinator
            complete = (response.extra or {}).get('generation_status') == 'complete'
            if not complete or owner._paid_ledger.selected != self._head_role:
                raise InitialHeadMissing('noncomplete_or_unchosen_initial_conversion')
            turn = super()._turn_from_response(response, prompt, seed)
            self._initial_head_pending = False
            return turn
        return super()._turn_from_response(response, prompt, seed)


# Includes the interrupted-action fields consumed by the native parent finally.
ADOPT_FIELDS = (
    '_sampling_seed', '_rng', '_stage', '_sample_serial', '_diagnostics',
    '_retained', '_retained_checkpoints', '_retained_index', '_decode_ledger',
    '_loop_counts', '_loop_stop', '_public_reviews', '_mh_timeouts',
    '_repair_rounds_used', '_task_instruction', '_experience_selection',
    '_live_record', '_turn_count', '_proposal_spent_sec', '_expected_prompt',
    '_prompt_mismatches', '_prompt_mismatch_details', '_branch_replay_mismatch_details',
    '_incumbent_session', '_incumbent_phase', '_incumbent_dirty',
    '_pending_action_turn', '_turn_work', '_execution_errors', '_stop_reason',
    '_sampling_error', '_checkpoint_images', '_live_images',
    '_saved_live_containers', '_completed_candidates', '_completed_candidate_count',
    '_completed_candidate_unique_count', '_final_selection', '_exact_hostname',
    '_speculative_environment_calls', '_transition_cache', '_cached_proposal_session',
    '_aux_responses', '_llm',
)
PREFIX_FIELDS = (
    '_stage', '_sample_serial', '_loop_counts', '_loop_stop', '_public_reviews',
    '_live_record', '_sampling_deadline', '_search_disabled_reason', '_mh_timeouts',
    '_repair_rounds_used', '_task_instruction', '_experience_selection',
    '_turn_count', '_proposal_spent_sec', '_decode_ledger', '_expected_prompt',
    '_prompt_mismatches', '_prompt_mismatch_details', '_branch_replay_mismatch_details',
    '_diagnostics', '_execution_errors', '_checkpoint_images', '_live_images',
    '_saved_live_containers', '_completed_candidates', '_completed_candidate_count',
    '_completed_candidate_unique_count', '_final_selection', '_incumbent_dirty',
    '_incumbent_phase',
)


class SameSlotSingleTailPrototype(PracticalExperienceMH):
    def __init__(self, *args, prototype_mode='argmax', injected_scorer=None,
                 protocol_seconds=510., scorer_token_reserve=0,
                 selection_seed=20261025, **kwargs):
        if prototype_mode not in ('argmax', 'mh_kappa1', 'full_guide'):
            raise ValueError('Unknown prototype mode')
        if prototype_mode != 'full_guide' and injected_scorer is None:
            raise ValueError('Prototype requires an injected scorer; no labels/weights loaded')
        self._prototype_args, self._prototype_kwargs = args, dict(kwargs)
        super().__init__(*args, **kwargs)
        if self.sampling_mode != 'guide' or self._mcmc_steps:
            raise ValueError('Prototype requires frozen guide with native trajectory MH disabled')
        if self._final_candidate_selection or not self._preserve_live_on_action_error:
            raise ValueError('Prototype requires no final reranker and preserve-live errors')
        self._configure_prototype(prototype_mode, injected_scorer, protocol_seconds,
                                  scorer_token_reserve, selection_seed)

    def _configure_prototype(self, mode, scorer, seconds, reserve, selection_seed):
        self._prototype_mode, self._injected_scorer = mode, scorer
        self._protocol_seconds = float(seconds)
        self._scorer_token_reserve = int(reserve)
        self._selection_rng = random.Random(selection_seed)
        self._clock = time.monotonic
        self._protocol_deadline = None
        self._prototype_workers = []
        self.prototype_record = dict(prototype=True, production_review_pending=True,
            mode=mode, scorer_weights_loaded=False, label_sources_opened=False)

    @property
    def _sampling_deadline(self):
        return getattr(self, '_native_sampling_deadline', None)

    @_sampling_deadline.setter
    def _sampling_deadline(self, value):
        fixed = getattr(self, '_protocol_deadline', None)
        self._native_sampling_deadline = min(value, fixed) if value is not None and fixed is not None else value

    async def _run_native_sample_cumulative(self, root_prompt, chat):
        return await super()._sample_cumulative(root_prompt, chat)

    async def _sample_cumulative(self, root_prompt, chat):
        start = self._clock()
        self._protocol_deadline = start+self._protocol_seconds
        self._sampling_deadline = self._protocol_deadline
        self.prototype_record.update(protocol_entry_monotonic=start,
            absolute_sampling_deadline=self._protocol_deadline)
        # Root bootstrap consumes the same510s; the existing reserve is for
        # publication/cleanup. Native deadline reinitialization is clamped.
        async with asyncio.timeout(self._protocol_seconds+self._sampling_boundary_reserve_sec):
            return await self._run_native_sample_cumulative(root_prompt, chat)

    async def _open_session(self, branches, index, cwd):
        if index != 0:
            raise RuntimeError('Same-slot prototype never opens another task session')
        await self._run_with_sampling_budget(
            self._profile_both_child_slots(branches), 'prototype_common_profile_bootstrap')
        return await self._run_with_sampling_budget(
            super()._open_session(branches, index, cwd), 'prototype_common_session_bootstrap')

    async def _profile_both_child_slots(self, branches):
        original = json.loads(await self._command(
            'sudo docker inspect '+shlex.quote(branches.base_container)))[0]['HostConfig']
        fields = ('Memory', 'MemorySwap', 'NanoCpus', 'CpuQuota', 'CpuPeriod',
                  'CpusetCpus', 'PidsLimit')
        expected = {key: original.get(key) for key in fields}
        if expected['Memory'] <= 0 or expected['NanoCpus'] <= 0:
            raise ValueError('Original explicit CPU/memory profile required')
        profiles = []
        for container in branches.branch_containers:
            command = ['sudo docker update', '--cpus', str(expected['NanoCpus']/1e9),
                       '--memory', str(expected['Memory'])]
            if expected['MemorySwap']:
                command += ['--memory-swap', str(expected['MemorySwap'])]
            if expected['CpusetCpus']:
                command += ['--cpuset-cpus', shlex.quote(expected['CpusetCpus'])]
            if expected['PidsLimit'] is not None:
                command += ['--pids-limit', str(expected['PidsLimit'])]
            await self._command(' '.join(command)+' '+shlex.quote(container))
            actual = json.loads(await self._command(
                'sudo docker inspect '+shlex.quote(container)))[0]['HostConfig']
            actual = {key: actual.get(key) for key in fields}
            if actual != expected:
                raise RuntimeError('Matched child HostConfig differs from original')
            profiles.append(dict(container=container, actual=actual))
        self.prototype_record['matched_child_profiles'] = profiles

    def _make_head_helper(self, role):
        kwargs = dict(self._prototype_kwargs)
        kwargs['logs_dir'] = self.logs_dir/('prototype-head-'+str(role))
        kwargs['logs_dir'].mkdir(exist_ok=True, parents=True)
        helper = PrototypeHeadGuide(*self._prototype_args, **kwargs)
        helper._environment, helper._branches = self._environment, self._branches
        for name in PREFIX_FIELDS:
            if hasattr(self, name):
                setattr(helper, name, copy.deepcopy(getattr(self, name)))
        helper._rng.setstate(self._rng.getstate())
        helper._sampling_seed = (self._sampling_seed+role*104729) % (2**31-1)
        helper._llm.configure_experience(self._llm.experience_guide,
                                       self._fixed_alpha, self._experience_beta)
        helper.returned_budget.used = self.returned_budget.used
        helper._retain(list(self._retained.turns), list(self._retained_checkpoints), 0)
        helper.arm_initial_head(self, role, self._paid_ledger)
        return helper

    def _adopt_helper(self, helper):
        for name in ADOPT_FIELDS:
            if hasattr(helper, name):
                setattr(self, name, getattr(helper, name))
        self._sampling_deadline = self._protocol_deadline
        self._selected_native_budget = helper.returned_budget
        # Native selected model keeps its own counter; owner summaries include
        # both paid heads. No model request is made after this final adoption.
        self.returned_budget = self._paid_ledger
        self.prototype_record.update(chosen_state_adopted=True,
            selected_native_used=helper.returned_budget.used,
            selected_native_limit=helper.returned_budget.limit,
            paid_ledger=self._paid_ledger.record())

    def _record_all_worker_compute(self):
        per_worker = [dict(getattr(worker._llm, 'sampling_compute', {}))
                      for worker in self._prototype_workers]
        aggregate = {}
        for record in per_worker:
            for name, value in record.items():
                aggregate[name] = aggregate.get(name, 0)+value
        self.prototype_record.update(worker_sampling_compute=per_worker,
                                     all_paid_worker_sampling_compute=aggregate)

    @staticmethod
    def _publish_first_interrupted_action(actor, error):
        # The frozen parent otherwise raises on empty retained history before
        # reaching its preserve-live block. Keep the actual first dirty action
        # using its existing publication function, in every comparison arm.
        if (not actor._retained.turns and getattr(actor, '_incumbent_dirty', False)
                and getattr(actor, '_preserve_live_on_action_error', False)):
            turn = actor._pending_action_turn
            actor._record_interrupted_turn(turn, actor._incumbent_session, error, '')
            checkpoint = ArtifactCheckpoint(None, actor._retained_checkpoints[-1].cwd,
                                            turn.sample_id)
            actor._retain([turn], actor._retained_checkpoints+[checkpoint], 0)
            actor._incumbent_phase = 'idle'

    async def _choose(self):
        barrier = dict(original_token_limit=self._paid_ledger.limit,
            prefix_used_tokens=self._paid_ledger.prefix,
            common_remaining_tokens=self._paid_ledger.limit-self._paid_ledger.used,
            common_remaining_seconds=max(0., self._sampling_deadline-self._clock()),
            head_cap=self._paid_ledger.head_cap,
            absolute_deadline=self._sampling_deadline)
        result = self._injected_scorer(self._gate.heads[0], self._gate.heads[1], barrier)
        if inspect.isawaitable(result):
            result = await result
        if not isinstance(result, ScorerResult):
            result = ScorerResult(float(result))
        if not math.isfinite(result.score):
            raise ValueError('Injected scorer returned a nonfinite score')
        self._paid_ledger.charge(result.returned_tokens, scorer=True)
        if self._prototype_mode == 'argmax':
            chosen = int(result.score > 0)
            kernel = dict(kind='argmax', score=result.score)
        else:
            initial = self._selection_rng.randrange(2)
            proposal = self._selection_rng.randrange(2)
            ratio = (proposal-initial)*result.score  # kappa fixed exactly1.
            log_uniform = math.log(max(self._selection_rng.random(), 1e-300))
            accepted = log_uniform < min(0., ratio)
            chosen = proposal if accepted else initial
            kernel = dict(kind='one_uniform_index_MH_step', kappa=1,
                initial=initial, proposal=proposal, score=result.score,
                log_ratio=ratio, log_uniform=log_uniform, accepted=accepted)
        self._paid_ledger.selected = chosen
        b = self._paid_ledger.limit-self._paid_ledger.used
        self._prototype_workers[chosen].returned_budget.select(b)
        self.prototype_record.update(selection=kernel, selected_role=chosen,
            barrier_before_scorer=barrier, remaining_tokens_at_selection=b)
        self._gate.choice.set_result(chosen)
        return chosen

    async def _search_saved(self, branches, root_chat, root_prompt, hostname, session, responses):
        # Capture the original public prefix before native partial-generation
        # context can append decoded incomplete text to either worker's prompt.
        self._scorer_initial_context = dict(
            root_messages=copy.deepcopy(root_chat.messages),
            root_prompt=copy.deepcopy(root_prompt))
        self.prototype_record.update(
            initial_public_root_messages=copy.deepcopy(root_chat.messages),
            initial_public_root_prompt=copy.deepcopy(root_prompt))
        if self._prototype_mode == 'full_guide':
            self.prototype_record.update(head_selection_enabled=False,
                                         guide_full_token_limit=self.returned_budget.limit)
            try:
                return await super()._search_saved(branches, root_chat, root_prompt,
                                                   hostname, session, responses)
            except BaseException as error:
                self._publish_first_interrupted_action(self, error)
                raise
        if self._retained.turns or self._retained_index != 0:
            raise ValueError('Prototype starts only at initial empty slot0 history')
        self._paid_ledger = PaidLedger(self.returned_budget.limit,
            self.returned_budget.used, self._scorer_token_reserve)
        self._gate = _HeadGate()
        self._prototype_workers = [self._make_head_helper(role) for role in (0, 1)]
        chats = [_clone_chat(root_chat) for _ in (0, 1)]
        for chat, helper in zip(chats, self._prototype_workers):
            chat._model = helper._llm  # _clone_chat otherwise aliases its model.
        tasks = [asyncio.create_task(helper._search_saved(branches, chat,
            root_prompt, hostname, session, responses))
            for helper, chat in zip(self._prototype_workers, chats)]
        ready = asyncio.create_task(self._gate.ready.wait())
        chosen = None
        try:
            await asyncio.wait([ready, *tasks], return_when=asyncio.FIRST_COMPLETED)
            if not self._gate.ready.is_set():
                failed = next(task for task in tasks if task.done())
                error = failed.exception()
                raise error or InitialHeadMissing('native_worker_finished_without_raw_head')
            chosen = await self._run_with_sampling_budget(self._choose(), 'prototype_head_selection')
            await tasks[chosen]
        finally:
            # Cancellation of the awaited chosen task unwinds its native model/
            # tool frame before state adoption, preserving interrupted actions.
            for task in [ready, *tasks]:
                if not task.done():
                    task.cancel()
            await asyncio.gather(ready, *tasks, return_exceptions=True)
            self._record_all_worker_compute()
            chosen = self._paid_ledger.selected
            if chosen is not None:
                selected_task = tasks[chosen]
                error = (asyncio.CancelledError() if selected_task.cancelled()
                         else selected_task.exception())
                if error is not None:
                    self._publish_first_interrupted_action(
                        self._prototype_workers[chosen], error)
                self._adopt_helper(self._prototype_workers[chosen])
            else:
                self.returned_budget = self._paid_ledger
                self.prototype_record.update(pair_missing=True,
                    paid_ledger=self._paid_ledger.record())
            if not self._gate.choice.done():
                self._gate.choice.cancel()
