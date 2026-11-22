"""One native c19 K1 canary: both first actions executed, selected live tail; no model/verifier."""
from __future__ import annotations

import argparse
import asyncio
import copy
import importlib.util
import json
import os
import shlex
import sys
import time
from pathlib import Path

ROOT = Path('/cpfs01/pnx/power_agent')
FROZEN = ROOT/'artifacts/research_action_boundary_v2_source_20261011'
SOURCE = Path(__file__).resolve().parents[1]
os.environ['LITELLM_LOCAL_MODEL_COST_MAP'] = 'True'
sys.path[:0] = [str(FROZEN), str(SOURCE), str(ROOT), '/cpfs01/pnx/terminal-bench-2-1']
from scripts.paired_external_collection_support import (
    TEMPLATE, CachedOnlyExternalEnvironment, cache_record)
from dotenv import load_dotenv
from loguru import logger
from harbor.llms.base import LLMResponse
from harbor.models.agent.context import AgentContext
from harbor.models.metric import UsageInfo
from harbor.models.task.task import Task
from harbor.models.trial.paths import TrialPaths
from power_agent.artifact_mcmc_power import ArtifactCheckpoint
from power_agent.experience_sampling_ablation import SamplingComputeLLM
from power_agent.reference_context import normalized

spec = importlib.util.spec_from_file_location('round28_native_K1_prototype',
    SOURCE/'scripts/prototype_K1_feedback_single_tail_round28.py')
proto = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = proto
spec.loader.exec_module(proto)

MARKER = '/tmp/round28-k1-first.txt'
TAIL = '/tmp/round28-k1-selected-tail.txt'
MODELS = []
RESOURCE_FIELDS = ('Memory', 'MemorySwap', 'NanoCpus', 'CpuQuota', 'CpuPeriod',
                   'CpusetCpus', 'PidsLimit')


class SyntheticNativeConstructorModel(SamplingComputeLLM):
    """Real backend constructor, explicit synthetic generation/token scores."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.role, self.fixture_turn = 0, 0
        self.fixture_calls, self.endpoint_requests = [], 0
        MODELS.append(self)
        async def block_endpoint(request):
            self.endpoint_requests += 1
            raise AssertionError('Native fixture must never request an actor endpoint')
        self._client.event_hooks['request'].append(block_endpoint)

    async def call(self, *args, **kwargs):
        raise AssertionError('Only synthetic native continuation and recorded publication are permitted')

    async def continue_action_response(self, **kwargs):
        assert not kwargs['prefix_token_ids'], 'This canary fixture is an initial complete-head probe'
        assert not kwargs['prefix_base_logprobs'] and not kwargs['prefix_proposal_logprobs']
        assert not kwargs.get('prefix_target_logprobs')
        self._rng.seed(kwargs['seed'])
        self.fixture_calls.append(dict(seed=kwargs['seed'], role=self.role,
                                       turn=self.fixture_turn))
        if self.fixture_turn == 0:
            word = 'primary' if self.role == 0 else 'secondary'
            command = ('export ROUND28_K1_STATE='+word+'; printf '+word+' > '+MARKER+
                '; printf "%s\\n" '+word.upper()+'_K1_EXECUTED\n')
            complete, count = False, 2 if self.role == 0 else 6
        elif self.fixture_turn == 1:
            command = ('test "$ROUND28_K1_STATE" = secondary && '
                'test "$(cat '+MARKER+')" = secondary && printf selected > '+TAIL+
                ' && printf "round28-k1-tail-confirmed\\n"\n')
            complete, count = True, 3
        else:
            command, complete, count = '', True, 3
        assert self.returned_budget.allowance(kwargs['max_new_tokens']) >= count
        self.returned_budget.charge(count)
        self.sampling_compute['synthetic_fixture_continuations'] = (
            self.sampling_compute.get('synthetic_fixture_continuations', 0)+1)
        payload = dict(analysis='Synthetic native controller fixture; no model sample.',
            plan='Test real first-action feedback and chosen shell continuity.',
            commands=[dict(keystrokes=command, duration=.2)] if command else [],
            task_complete=complete)
        ids = [100*self.role+10*self.fixture_turn+i for i in range(count)]
        self.fixture_turn += 1
        await asyncio.sleep(0)
        return LLMResponse(content=json.dumps(payload), reasoning_content='Synthetic fixture reasoning.',
            model_name=self.model_name,
            usage=UsageInfo(prompt_tokens=3, completion_tokens=count, cache_tokens=0, cost_usd=0),
            completion_token_ids=ids, prompt_token_ids=[1, 2, 3], logprobs=[-.2]*count,
            extra=dict(generation_status='complete', target_logprobs=[-.2]*count,
                synthetic_fixture=True, dual_logprobs=dict(base_logprobs=[-.2]*count,
                    proposal_logprobs=[-.2]*count, seed=kwargs['seed'])))


# The same model subclass is constructed independently by the unmodified
# prototype's real helper constructor. This affects this probe process only.
proto.FeedbackHeadGuide.LLM_CLASS = SyntheticNativeConstructorModel


class ObservedNativePrototype(proto.FeedbackSingleTailPrototype):
    LLM_CLASS = SyntheticNativeConstructorModel

    def _make_head_helper(self, role):
        helper = super()._make_head_helper(role)
        helper._llm.role = role
        return helper

    async def _inspect(self, container):
        result = json.loads(await self._command('sudo docker inspect '+shlex.quote(container)))[0]
        return dict(name=container, paused=result['State']['Paused'],
                    resources={key: result['HostConfig'].get(key) for key in RESOURCE_FIELDS})

    async def _profile_both_child_slots(self, branches):
        await super()._profile_both_child_slots(branches)
        cgroups=[]
        for container in branches.branch_containers:
            command='sudo docker exec '+shlex.quote(container)+' /bin/sh -c '+shlex.quote(
                'printf "memory="; cat /sys/fs/cgroup/memory.max; '
                'printf "cpu="; cat /sys/fs/cgroup/cpu.max')
            cgroups.append((await self._command(command)).strip())
        assert cgroups==['memory=2147483648\ncpu=100000 100000']*2
        self.native_observations['both_slot_kernel_limits_before_first_action']=cgroups
        self.native_observations['original_branch_names']=list(branches.branch_containers)

    async def _choose(self):
        branches=self._branches
        parent=await self._inspect(branches.base_container)
        slots=[await self._inspect(name)for name in branches.branch_containers]
        heads=self._gate.heads
        assert parent['paused'] and all(s['paused']for s in slots)
        assert parent['resources']==slots[0]['resources']==slots[1]['resources']
        assert parent['resources']['Memory']==2147483648 and parent['resources']['NanoCpus']==1000000000
        assert heads[0]['branch_index']==0 and heads[1]['branch_index']==1
        assert heads[0]['session']is not heads[1]['session']
        assert 'PRIMARY_K1_EXECUTED' in heads[0]['observation']
        assert 'SECONDARY_K1_EXECUTED' in heads[1]['observation']
        assert all(len(w._llm.fixture_calls)==1 for w in self._prototype_workers)
        self.native_observations.update(paused_parent_at_selection=parent,
            both_slots_paused_at_selection=slots,
            actual_first_feedback=[heads[i]['observation']for i in(0,1)],
            distinct_slot_sessions=True,selected_before_second_model_request=True)
        return await super()._choose()

    async def _promote(self, branches, index):
        assert index==1
        slots=[await self._inspect(name)for name in branches.branch_containers]
        assert slots[0]['paused'] and not slots[1]['paused']
        assert len(self._prototype_workers[0]._llm.fixture_calls)==1
        assert len(self._prototype_workers[1]._llm.fixture_calls)==3
        self.native_observations['before_promotion_slots']=slots
        return await super()._promote(branches,index)


def actor_kwargs(configuration):
    kwargs = copy.deepcopy(configuration['agents'][0]['kwargs'])
    kwargs.update(api_base='http://127.0.0.1:9/v1', total_token_limit=8192,
                  sampling_budget_sec=600., sampling_mode='guide',
                  experience_index_path=str(ROOT/'data/tmax_cohort16_guide_compile_20261011/compiled_experiences.json'))
    return kwargs


async def main(args):
    load_dotenv('/cpfs01/pnx/terminal-bench-2-1/pnx/.env')
    for name in ('http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'all_proxy', 'ALL_PROXY'):
        os.environ.pop(name, None)
    os.environ['OPENAI_API_KEY'] = 'synthetic-fixture-no-endpoint'
    logger.remove(); logger.disable('agentbay')
    paths = TrialPaths(ROOT/'artifacts'/args.name); paths.mkdir()
    configuration = json.loads(TEMPLATE.read_text())
    task = Task(ROOT/'data/tmax_executable_cohort16_tasks_20261011/task_000000_c19dda5b')
    actor = ObservedNativePrototype(logs_dir=paths.agent_dir,
        model_name=configuration['agents'][0]['model_name'], prototype_mode='argmax',
        injected_scorer=lambda primary, secondary, barrier: proto.ScorerResult(1., 0),
        protocol_seconds=510., **actor_kwargs(configuration))
    actor.native_observations = {}
    assert normalized(task.instruction) in actor._experience_context.records
    report = dict(phase='prepared', passed=False, cleanup_complete=False, launch_requested=args.launch,
        source=str(Path(__file__).resolve()), frozen_source=str(FROZEN),
        python_version=sys.version.split()[0], task='task_000000_c19dda5b',
        real_model_calls=0, hidden_official_tests_uploaded_or_run=False,
        synthetic_token_ids_logprobs_usage=True, native_model_distribution_verified=False,
        learned_scorer_used=False, benchmark_reward_or_gain_claim=False,
        actual_constructor_public_instruction_membership_preflight=True,
        original_task_resources=dict(cpus=1, memory_mb=2048), started_at=time.time())
    output = paths.trial_dir/'report.json'
    checkpoint = paths.trial_dir/'source_checkpoint'
    checkpoint.mkdir(exist_ok=True)
    sources = [Path(__file__).resolve(), SOURCE/'scripts/prototype_K1_feedback_single_tail_round28.py',
               SOURCE/'scripts/prototype_round25_same_slot_single_tail.py',
               FROZEN/'power_agent/factorial_artifact_mcmc_power.py',
               FROZEN/'power_agent/artifact_mcmc_power.py',
               FROZEN/'power_agent/practical_experience_mh.py',
               FROZEN/'power_agent/diagnostic_experience_power.py']
    for source in sources:
        (checkpoint/source.name).write_bytes(source.read_bytes())
    report['source_checkpoint'] = str(checkpoint)
    def save():
        output.write_text(json.dumps(report, indent=2)+'\n')
    save()
    if not args.launch:
        actor._environment = None
        actor._branches = None
        actor._checkpoint_images, actor._live_images = {'prepare-only'}, {0: 'prepare-only', 1: 'prepare-only'}
        actor._saved_live_containers = set()
        actor._retain([], [ArtifactCheckpoint('prepare-only', '/', 0)], 0)
        actor._paid_ledger = proto.PaidLedger(8192)
        helpers = [actor._make_head_helper(role) for role in (0, 1)]
        assert len(MODELS) == 3 and helpers[0]._llm is not helpers[1]._llm
        report.update(phase='actual_constructor_helpers_prepared_without_VM',
                      actual_model_constructors=len(MODELS), preparation_passed=True)
        for model in MODELS:
            await model._client.aclose()
        save(); print(json.dumps(dict(report=str(output), preparation_passed=True, VM_calls=0)))
        return
    cache = ROOT/'artifacts/tmax_native_training_image_cache_public_base_retry_20261011'
    cache_path, cache_metadata = cache_record(task, cache)
    kwargs = copy.deepcopy(configuration['environment']['kwargs']); kwargs.pop('hf_endpoint', None)
    kwargs.update(native_image_cache=cache, score_before_artifact_collection=False)
    environment = CachedOnlyExternalEnvironment(environment_dir=task.paths.environment_dir,
        environment_name='round28-native-K1-canary', session_id=args.name,
        trial_paths=paths, task_env_config=task.config.environment, **kwargs)
    report.update(cache_record=str(cache_path), phase='native_starting')
    save()
    try:
        await environment.start(force_build=False)
        report.update(vm_session=environment._session.session_id, phase='native_environment_ready',
                      native_import_validated=environment.build_report['native_import_validated'])
        save()
        await actor.setup(environment)
        original = await actor._inspect(environment._container_name)
        assert original['resources']['Memory'] == 2147483648
        assert original['resources']['NanoCpus'] == 1000000000
        initial = await environment.exec('test ! -e '+MARKER+' && test ! -e '+TAIL, timeout_sec=30)
        assert initial.return_code == 0
        context = AgentContext()
        await actor.run(task.instruction, environment, context)
        chosen, loser = actor._prototype_workers[1], actor._prototype_workers[0]
        assert actor._llm is chosen._llm and actor._rng is chosen._rng
        assert actor._incumbent_session is chosen._incumbent_session
        assert len(loser._retained.turns) == 1 and loser._sample_serial == 1
        assert 'PRIMARY_K1_EXECUTED' in loser._retained.turns[0].observation
        assert actor._retained_index == 1
        assert actor.prototype_record['selected_role'] == 1
        assert actor._retained_state_published and actor._publish_index == len(actor._selected_state.turns)
        assert actor._retained.turns[0].response is actor._gate.heads[1]['response']
        assert len(actor._retained.turns) == 3 and actor._retained.turns[-1].terminal
        assert 'round28-k1-tail-confirmed' in actor._retained.turns[1].terminal_output
        assert actor.prototype_record['paid_ledger']['heads'] == [2, 6]
        assert actor.prototype_record['paid_ledger']['selected_tail'] == 6
        assert actor.returned_budget.used == 14 and context.n_output_tokens == 14
        readback = await environment.exec('cat '+MARKER+' && printf "\\n" && cat '+TAIL+
                                         ' && printf "\\n"', timeout_sec=30)
        assert readback.return_code == 0 and readback.stdout.strip() == 'secondary\nselected'
        assert environment._active_branch_set is None
        live_names=(await actor._command('sudo docker ps -a --format "{{.Names}}"')).splitlines()
        old_names=actor.native_observations['original_branch_names']
        assert not any(name in live_names for name in old_names)
        actor.native_observations['obsolete_child_container_names_absent']=old_names
        final = await actor._inspect(environment._container_name)
        assert not final['paused'] and final['resources'] == original['resources']
        assert all(model.endpoint_requests == 0 for model in MODELS)
        report.update(phase='completed', passed=True, original_profile=original,
            final_promoted_profile=final, native_observations=actor.native_observations,
            marker_readback=dict(return_code=readback.return_code, stdout=readback.stdout),
            prototype_record=actor.prototype_record, chosen_native_seed=actor._sampling_seed,
            chosen_session_identity_adopted=True, chosen_model_RNG_identity_adopted=True,
            loser_turns_published=0, both_first_actions_really_executed=True,
            actual_model_constructors=len(MODELS), endpoint_requests=0,
            synthetic_fixture_calls=[model.fixture_calls for model in MODELS],
            recorded_publication_complete=True, retained_turns=3, paid_context_output_tokens=context.n_output_tokens,
            publication_remote_model_calls=0,
            source_checkpoint_byte_equal=all(source.read_bytes() == (checkpoint/source.name).read_bytes()
                                             for source in sources),
            scope='One actual cached c19 native VM: two distinct first-action tool sessions/paused live-state selection/chosen state continuity/promotion/publication; synthetic model response fixtures only.')
        save()
    except BaseException as error:
        report.update(phase='error', passed=False, error=f'{type(error).__name__}: {error}')
        save()
        raise
    finally:
        try:
            await environment.stop(delete=True)
            report['cleanup_complete'] = True
        except BaseException as error:
            report['cleanup_error'] = f'{type(error).__name__}: {error}'
            raise
        finally:
            for model in MODELS:
                await model._client.aclose()
            report.update(ended_at=time.time(), elapsed_seconds=time.time()-report['started_at'])
            save()
    print(json.dumps(dict(report=str(output), passed=report['passed'],
                          vm_session=report.get('vm_session'), cleanup_complete=report['cleanup_complete'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', default='round28_K1_feedback_single_tail_native_c19_20261012')
    parser.add_argument('--launch', action='store_true', help='Run the one user-authorized native VM canary')
    asyncio.run(main(parser.parse_args()))
