"""Meaningful offline native-loop probe: fake models/session, no actor or VM."""
from __future__ import annotations

import asyncio
import copy
import importlib.util
import json
import os
import random
import shlex
import sys
import time
from collections import Counter, OrderedDict
from pathlib import Path
from types import SimpleNamespace

ROOT = Path('/cpfs01/pnx/power_agent')
FROZEN = ROOT/'artifacts/research_action_boundary_v2_source_20261011'
os.environ['LITELLM_LOCAL_MODEL_COST_MAP'] = 'True'
sys.path[:0] = [str(FROZEN), str(ROOT), '/cpfs01/pnx/terminal-bench-2-1']
spec = importlib.util.spec_from_file_location('round25_single_tail_prototype',
    ROOT/'scripts/prototype_round25_same_slot_single_tail.py')
proto = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = proto
spec.loader.exec_module(proto)

from harbor.llms.base import LLMResponse
from harbor.llms.chat import Chat
from harbor.models.metric import UsageInfo
from power_agent.artifact_mcmc_power import ArtifactCheckpoint
from power_agent.diagnostic_experience_power import ReturnedTokenBudget
from power_agent.factorial_artifact_mcmc_power import ExactTokenTrajectoryPowerMCMC
from research.agents.public_prefix_branch_smc_20260830 import _clone_chat


class FakeModel:
    supports_experience_target = True
    max_tokens = 80
    experience_guide = 'frozen fake training guide'

    def __init__(self, role, *, invalid=False, empty_terminal=False, long_head=0):
        self.role, self.invalid = role, invalid
        self.empty_terminal, self.long_head = empty_terminal, long_head
        self._rng = random.Random(role+700)
        self.turn = 0
        self.requests = []
        self.sampling_compute = {}
        self.tokenizer = SimpleNamespace(decode=lambda ids, **kw: 'fake partial tokens')

    async def continue_action_response(self, **kw):
        assert len(kw['prefix_token_ids']) == len(kw['prefix_base_logprobs'])
        assert len(kw['prefix_token_ids']) == len(kw['prefix_proposal_logprobs'])
        assert len(kw['prefix_token_ids']) == len(kw['prefix_target_logprobs'] or [])
        self._rng.seed(kw['seed'])
        self.requests.append(copy.deepcopy(kw))
        width = ((self.long_head or (2 if self.role == 0 else 6))
                 if self.turn == 0 else 3)
        before = len(kw['prefix_token_ids'])
        allowance = self.returned_budget.allowance(kw['max_new_tokens'])
        count = min(width-before, allowance)
        await asyncio.sleep(0)  # Both native head controllers can interleave.
        self.returned_budget.charge(count)
        self.sampling_compute['model_requests'] = self.sampling_compute.get('model_requests', 0)+1
        ids = kw['prefix_token_ids'] + [100*self.role+10*self.turn+i
                                      for i in range(before, before+count)]
        complete = len(ids) == width
        status = 'complete' if complete else 'length'
        if self.invalid and self.turn == 0 and complete:
            status = 'incomplete_reasoning'
        payload = dict(role=self.role, commands=[] if self.empty_terminal else
                       [f'fake-role{self.role}-turn{self.turn}'],
                       task_complete=self.turn > 0 or self.empty_terminal)
        response = LLMResponse(content=json.dumps(payload) if status == 'complete' else '',
            reasoning_content='fake raw reasoning', model_name='offline-fake-model',
            usage=UsageInfo(prompt_tokens=3+before, completion_tokens=count,
                            cache_tokens=0, cost_usd=0),
            completion_token_ids=ids, prompt_token_ids=[1, 2, 3]+kw['prefix_token_ids'],
            logprobs=[-.2]*len(ids), extra=dict(generation_status=status,
                target_logprobs=[-.2]*len(ids), dual_logprobs=dict(
                    base_logprobs=[-.2]*len(ids), proposal_logprobs=[-.2]*len(ids),
                    seed=kw['seed'])))
        if complete:
            self.turn += 1
        return response


class FakeSession:
    def __init__(self, interrupt=False):
        self.commands, self.advances = [], []
        self.interrupt = interrupt
        self.action_started = asyncio.Event()
        self.environment = SimpleNamespace(session_id='offline-shared-slot0')


class FakeNativeHooks:
    """Replace only external action/context/checkpoint I/O, keep native loops."""
    def _event(self, event, **kw):
        self.fake_events.append((event, kw))

    def _context_for_state(self, root_chat, root_prompt, turns):
        chat = _clone_chat(root_chat)
        assert chat._model is self._llm
        prompt = root_prompt if not turns else turns[-1].observation
        return chat, prompt, bool(turns and turns[-1].pending_completion_after)

    def _parse(self, response):
        payload = json.loads(response.content)
        commands = [SimpleNamespace(keystrokes=s, duration_sec=0)
                    for s in payload['commands']]
        return commands, payload['task_complete'], '', '', ''

    async def _advance_turn_in_branch(self, turn, session, pending, **kwargs):
        role = self._llm.role
        session.advances.append(role)
        session.commands.extend((role, c.keystrokes) for c in turn.commands)
        session.action_started.set()
        if session.interrupt:
            await asyncio.sleep(.2)
        turn.observation = turn.terminal_output = f'fake observed role{role}'
        turn.pending_completion_after = False
        turn.terminal = turn.complete
        return turn.observation, False, turn.terminal

    async def _save_checkpoint(self, branches, index, session, sample_id):
        assert index == 0
        return ArtifactCheckpoint(None, '/fake-cwd', sample_id)

    def _retain(self, turns, checkpoints, index):
        self._retained = SimpleNamespace(turns=list(turns))
        self._retained_checkpoints = list(checkpoints)
        self._retained_index = index
        self._incumbent_dirty = False


def initialize_fake(actor, role, *, limit=16, model=None):
    actor._llm = model or FakeModel(role)
    actor.returned_budget = ReturnedTokenBudget(limit)
    actor._llm.returned_budget = actor.returned_budget
    actor._sampling_seed = 111+role*104729
    actor._rng = random.Random(111)
    actor._stage = actor._sample_serial = actor._turn_count = 0
    actor._diagnostics = actor.fake_events = []
    actor._aux_responses = []
    actor._mcmc_steps = 0
    actor._block_size, actor._block_num = 4, None
    actor._proposal_temperature = actor._fixed_alpha = actor._experience_beta = 1.
    actor._score_mode = 'strict_full_score'
    actor._meaningful_action_limit, actor._max_episodes = 128, 1000000
    actor._loop_counts, actor._loop_stop = Counter(), False
    actor._public_reviews = actor._mh_timeouts = actor._repair_rounds_used = 0
    actor._task_instruction, actor._experience_selection = 'fake public task', []
    actor._live_record = {}
    actor._proposal_spent_sec = 0.
    actor._search_disabled_reason = None
    actor._decode_ledger = None
    actor._incumbent_generation_attempts = 1
    actor._exact_repetition_tail_tokens = 0
    actor._transition_cache_size, actor._transition_cache = 0, OrderedDict()
    actor._final_candidate_selection = False
    actor._preserve_live_on_action_error = True
    actor._completed_candidates = []
    actor._completed_candidate_count = actor._completed_candidate_unique_count = 0
    actor._final_selection = None
    actor._saved_live_containers = set()
    actor._checkpoint_images, actor._live_images = {'fake-root'}, {0: 'fake-root', 1: 'fake-root'}
    actor._incumbent_dirty, actor._incumbent_phase = False, 'idle'
    actor._execution_errors = []
    actor._expected_prompt = None
    actor._prompt_mismatches = 0
    actor._prompt_mismatch_details = actor._branch_replay_mismatch_details = []
    actor._environment = SimpleNamespace()
    actor._branches = SimpleNamespace(base_container='fake-parent',
                                     branch_containers=('fake-slot0', 'fake-slot1'))
    actor._retain([], [ArtifactCheckpoint('fake-root', '/fake-cwd', 0)], 0)


class FakeHead(FakeNativeHooks, proto.PrototypeHeadGuide):
    pass


class FakeOwner(FakeNativeHooks, proto.SameSlotSingleTailPrototype):
    def _make_head_helper(self, role):
        helper = object.__new__(FakeHead)
        model = self.models[role]
        initialize_fake(helper, role, limit=self.returned_budget.limit, model=model)
        helper._sampling_deadline = self._sampling_deadline
        helper._environment, helper._branches = self._environment, self._branches
        helper.arm_initial_head(self, role, self._paid_ledger)
        return helper

    async def _command(self, command):
        # A fake docker protocol checks that BOTH allocated slots are profiled.
        self.fake_profile_commands.append(command)
        parts = shlex.split(command)
        if parts[:3] == ['sudo', 'docker', 'inspect']:
            return json.dumps([dict(HostConfig=self.fake_profiles[parts[-1]])])
        assert parts[:3] == ['sudo', 'docker', 'update']
        self.fake_profiles[parts[-1]] = dict(self.fake_profiles['fake-parent'])
        return ''

    async def _run_native_sample_cumulative(self, root_prompt, chat):
        # Emulate the native late deadline assignment to exercise the clamp.
        self._sampling_deadline = time.monotonic()+999
        assert self._sampling_deadline == self._protocol_deadline
        await self._run_with_sampling_budget(self._profile_both_child_slots(self._branches),
                                             'offline_profile_bootstrap')
        try:
            await self._search_saved(self._branches, chat, root_prompt,
                                     'fake-host', self.session, self.responses)
        except BaseException as error:
            self.fake_error = error
            raise
        return self._retained


def make_owner(mode, scorer, *, seconds=1., reserve=0, invalid=False,
               empty_terminal=False, interrupt=False, long_head=0,
               secondary_long_head=0):
    owner = object.__new__(FakeOwner)
    initialize_fake(owner, 0, model=FakeModel(0, long_head=long_head))
    owner._configure_prototype(mode, scorer, seconds, reserve, 17)
    owner._sampling_boundary_reserve_sec = .3
    owner.models = [FakeModel(0), FakeModel(1, invalid=invalid,
                                         empty_terminal=empty_terminal,
                                         long_head=secondary_long_head)]
    owner.session, owner.responses = FakeSession(interrupt), []
    owner.fake_profile_commands = []
    profile = dict(Memory=2147483648, MemorySwap=4294967296, NanoCpus=1000000000,
                   CpuQuota=0, CpuPeriod=0, CpusetCpus='', PidsLimit=-1)
    owner.fake_profiles = {'fake-parent': profile,
                          'fake-slot0': {k: 0 for k in profile},
                          'fake-slot1': {k: 0 for k in profile}}
    return owner


async def execute(owner):
    chat = Chat(owner._llm, interleaved_thinking=False)
    chat.messages.append(dict(role='user', content='original shared public prefix'))
    await owner._sample_cumulative('identical public raw-head prompt', chat)
    assert owner.fake_profiles['fake-slot0'] == owner.fake_profiles['fake-parent']
    assert owner.fake_profiles['fake-slot1'] == owner.fake_profiles['fake-parent']


async def probe():
    assert str(Path(ExactTokenTrajectoryPowerMCMC._search_saved.__code__.co_filename)).startswith(str(FROZEN))
    records = []
    for score, chosen in [(1., 1), (-1., 0)]:
        owner = make_owner('argmax', lambda a, b, barrier: proto.ScorerResult(score, 1), reserve=1)
        await execute(owner)
        assert set(owner.session.advances) == {chosen}
        assert owner._llm is owner.models[chosen]
        assert owner._prototype_workers[0]._llm is not owner._prototype_workers[1]._llm
        assert owner._prototype_workers[0]._llm._rng is not owner._prototype_workers[1]._llm._rng
        ledger = owner.prototype_record['paid_ledger']
        assert ledger['heads'] == [2, 6] and ledger['scorer'] == 1
        assert ledger['selected_tail'] == 3 and ledger['paid_total'] == 12
        assert owner.returned_budget.used == 12
        assert owner._selected_native_budget.used == ledger['heads'][chosen]+3
        loser = owner._prototype_workers[1-chosen]
        assert not loser._retained.turns and loser._sample_serial == 0
        assert owner._retained.turns[0].response is owner._gate.heads[chosen]['response']
        assert owner._rng is owner._prototype_workers[chosen]._rng
        # Role1 head spans a native stage: its second request reuses exact IDs.
        second = owner.models[1].requests[1]
        assert second['prefix_token_ids'] == [100+i for i in range(4)]
        assert len(second['prefix_target_logprobs']) == 4
        assert owner.models[0].requests[0]['prompt'] == owner.models[1].requests[0]['prompt']
        assert owner.models[0].requests[0]['message_history'] == owner.models[1].requests[0]['message_history']
        assert owner.models[0].requests[0]['seed'] != owner.models[1].requests[0]['seed']
        assert owner._sampling_seed == 111+chosen*104729
        assert owner.prototype_record['all_paid_worker_sampling_compute']['model_requests'] == sum(
            len(model.requests) for model in owner.models)
        assert owner._scorer_initial_context['root_prompt'] == 'identical public raw-head prompt'
        assert owner._scorer_initial_context['root_messages'] == [
            dict(role='user', content='original shared public prefix')]
        owner._gate.heads[1]['root_messages'][0]['content'] = 'mutated worker-local context'
        assert owner._scorer_initial_context['root_messages'][0]['content'] == 'original shared public prefix'
        assert owner.prototype_record['initial_public_root_messages'][0]['content'] == 'original shared public prefix'
        records.append(dict(case='argmax_role'+str(chosen), ledger=ledger,
                            selected_native_used=owner._selected_native_budget.used,
                            tools=owner.session.commands,
                            first_head_seed=[m.requests[0]['seed'] for m in owner.models],
                            chosen_stage=owner._stage, raw_head_response_unchanged=True,
                            immutable_initial_public_context=True,
                            all_paid_model_requests=owner.prototype_record['all_paid_worker_sampling_compute']['model_requests']))

    owner = make_owner('full_guide', None, long_head=10)
    await execute(owner)
    assert len(owner._llm.requests) >= 4
    assert len(owner._retained.turns[0].response.completion_token_ids) == 10
    assert owner.returned_budget.used == 13
    assert owner._prototype_workers == [] and not hasattr(owner, '_paid_ledger')
    assert owner.prototype_record['guide_full_token_limit'] == 16
    records.append(dict(case='matched_full_guide_head_exceeds_pair_H', head_tokens=10,
                        total_tokens=13, both_child_profiles_matched=True))

    owner = make_owner('argmax', lambda a, b, barrier: 1., invalid=True)
    try:
        await execute(owner)
        raise AssertionError('Noncomplete initial head should fail before tools')
    except proto.InitialHeadMissing:
        pass
    assert owner.session.advances == [] and owner.session.commands == []
    assert owner.prototype_record['paid_ledger']['paid_total'] == 8
    assert owner.returned_budget.used == 8
    records.append(dict(case='noncomplete_initial_pretool_guard', tools=0,
                        already_paid=8, missing_not_reward_zero=True))

    owner = make_owner('argmax', lambda a, b, barrier: 1., secondary_long_head=10)
    try:
        await execute(owner)
        raise AssertionError('Incomplete head should stop at its fixed paid cap')
    except proto.InitialHeadMissing:
        pass
    ledger = owner.prototype_record['paid_ledger']
    assert ledger['heads'] == [2, 8] and ledger['paid_total'] == 10
    assert owner.returned_budget.used == 10
    assert ledger['selected_role'] is None and ledger['selected_tail'] == 0
    assert owner.session.advances == [] and owner.session.commands == []
    assert not owner._retained.turns
    records.append(dict(case='partial_head_cap_charged_pretool_missing', ledger=ledger,
                        tools=0, no_dirtyturn_or_redraw=True))

    owner = make_owner('argmax', lambda a, b, barrier: 1., empty_terminal=True)
    await execute(owner)
    assert owner._retained.turns[0].terminal and not owner._retained.turns[0].commands
    assert owner.session.commands == [] and owner.session.advances == [1]
    assert owner.prototype_record['paid_ledger']['selected_tail'] == 0
    records.append(dict(case='empty_terminal_first_complete_kept', tail_tokens=0,
                        no_redraw=True))

    for mode in ['argmax', 'full_guide']:
        owner = make_owner(mode, (lambda a, b, barrier: 1.) if mode=='argmax' else None,
                           seconds=.02, interrupt=True)
        try:
            await execute(owner)
            raise AssertionError('Fake action should reach fixed absolute deadline')
        except TimeoutError:
            pass
        assert len(owner._retained.turns) == 1
        turn = owner._retained.turns[0]
        assert not turn.terminal and 'Execution was interrupted' in turn.observation
        assert owner._retained_checkpoints[-1].image is None
        assert owner._incumbent_dirty is False
        assert set(owner.session.advances) == ({1} if mode=='argmax' else {0})
        if mode=='argmax':
            assert owner.prototype_record['chosen_state_adopted']
        records.append(dict(case=mode+'_first_action_deadline_publication',
                            actual_pending_action_retained=True,
                            reset_deadline_blocked=True, terminal=False))

    for mode in ['argmax', 'full_guide']:
        owner = make_owner(mode, (lambda a, b, barrier: 1.) if mode=='argmax' else None,
                           interrupt=True)
        task = asyncio.create_task(execute(owner))
        await owner.session.action_started.wait()
        task.cancel()
        try:
            await task
            raise AssertionError('External cancellation must propagate')
        except asyncio.CancelledError:
            pass
        assert len(owner._retained.turns) == 1
        assert not owner._retained.turns[0].terminal and not owner._incumbent_dirty
        assert owner._retained_checkpoints[-1].image is None
        assert set(owner.session.advances) == ({1} if mode=='argmax' else {0})
        if mode == 'argmax':
            assert owner.prototype_record['chosen_state_adopted']
            assert not owner._prototype_workers[0]._retained.turns
        records.append(dict(case=mode+'_external_cancel_first_action',
                            cancellation_propagated=True, chosen_state_retained=True,
                            loser_published=False))

    owner = make_owner('mh_kappa1', lambda a, b, barrier: .001)
    await execute(owner)
    selection = owner.prototype_record['selection']
    assert selection['kappa'] == 1 and selection['kind'] == 'one_uniform_index_MH_step'
    expected_rng = random.Random(17)
    assert selection['initial'] == expected_rng.randrange(2)
    assert selection['proposal'] == expected_rng.randrange(2)
    assert set(owner.session.advances) == {owner.prototype_record['selected_role']}
    records.append(dict(case='fixed_kappa1_uniform_index_MH', selection=selection,
                        actor_rng_not_consumed_by_selector=True))

    for score, expected in [(-5., 0), (.001, 1)]:
        owner = make_owner('mh_kappa1', lambda a, b, barrier: score)
        owner._selection_rng = random.Random(6)  # Fixed probe fixture, not deployment tuning.
        await execute(owner)
        selection = owner.prototype_record['selection']
        assert selection['initial'] == 0 and selection['proposal'] == 1
        assert selection['log_ratio'] == score
        assert selection['accepted'] == (expected == 1)
        assert owner.prototype_record['selected_role'] == expected
        assert set(owner.session.advances) == {expected}
        records.append(dict(case='fixed_kappa1_nonself_'+('reject' if expected==0 else 'accept'),
                            selection=selection, selected_role=expected))

    # Prefix and rejected head fees stay in a separate aggregate counter.
    ledger = proto.PaidLedger(20, prefix=3, scorer_reserve=1)
    native = [ReturnedTokenBudget(20), ReturnedTokenBudget(20)]
    for n in native:
        n.used = 3
    wrapped = [proto.NativePaidBudget(n, ledger, i) for i, n in enumerate(native)]
    wrapped[0].charge(2); wrapped[1].charge(4); ledger.charge(1, scorer=True)
    ledger.selected = 1; wrapped[1].select(20-ledger.used); wrapped[1].charge(5)
    assert ledger.record()['paid_total'] == 15 and wrapped[1].used == 12
    records.append(dict(case='prefix_once_rejected_head_scorer_and_tail_paid',
                        ledger=ledger.record(), selected_native_used=wrapped[1].used))

    result = dict(passed=True, authoritative_native_source=str(FROZEN),
        python_version=sys.version.split()[0],
        native_base_import=str(Path(ExactTokenTrajectoryPowerMCMC._search_saved.__code__.co_filename)),
        native_search_and_partial_loops_exercised=True, fake_cases=records,
        model_API_calls=0, actors_run=0, VM_calls=0, encoder_calls=0,
        labels_read=False, heldout_read=False, production_code_changed=False,
        minimal_integration_contract=dict(
            source=str(ROOT/'scripts/prototype_round25_same_slot_single_tail.py'),
            class_name='SameSlotSingleTailPrototype',
            source_resolution='Frozen v2 directory must precede root and terminal-bench on sys.path before importing the prototype.',
            native_kwargs=dict(sampling_mode='guide', sampling_budget_sec=600,
                               sampling_boundary_reserve_sec=90, total_token_limit=8192),
            prototype_kwargs=dict(protocol_seconds=510, scorer_token_reserve=0,
                                  prototype_mode='argmax or mh_kappa1 or full_guide'),
            scorer='Injected sync/async callable(primary_head, secondary_head, barrier) returns ScorerResult(secondary_minus_primary, returned_tokens).',
            initial_context='Read owner._scorer_initial_context before worker-local generation context; fields root_messages and root_prompt.',
            head_fields=['response.content', 'response.reasoning_content', 'paid_returned_tokens'],
            all_paid_accounting='prototype_record.paid_ledger and all_paid_worker_sampling_compute; native shared responses also include both heads.',
            slot_contract='Both complete raw-head coroutines share slot0/session; only selected worker converts and executes the first action. Slot1 is profiled and unused.',
            client_review_pending='This probe bypasses actual model construction, Docker/session bootstrap, promotion, and Harbor publication through fake external-I/O hooks.'),
        limitations=['Offline fake action/context/checkpoint I/O; no native VM or backend canary.',
                     'Resource startup transient inherits existing branch creation behavior; matched profiles are checked before actor generation.',
                     'Injected score only. Learned coefficient/encoder integration requires separate review.',
                     'A common bootstrap/source profile is matched to the full-guide scaffold, not naked Terminus.'])
    output = ROOT/'artifacts/round25_same_slot_single_tail_offline_probe_20261012.json'
    output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(dict(report=str(output), passed=True, cases=len(records),
                          real_model_calls=0, VM_calls=0)))


if __name__ == '__main__':
    asyncio.run(probe())
