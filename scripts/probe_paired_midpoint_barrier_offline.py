"""Real archived response objects; stub actors/containers, no native run."""
import asyncio
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from scripts.paired_external_collection_support import ROOT, head_module, module
from scripts.probe_paired_head_barrier_offline import actor, native_response
from scripts.probe_pre_tool_value_telemetry_offline import turn
from power_agent.diagnostic_experience_power import TotalDecodeExhausted

spec = importlib.util.spec_from_file_location('paired_midpoint_barrier_collection',
                                            ROOT/'power_agent/paired_midpoint_barrier_collection.py')
mid_module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mid_module
spec.loader.exec_module(mid_module)
SOURCE = ROOT/'artifacts/paired_external_collection_L8192_20261012/tmax-L8192-c19dda5b-initial-head-q35-training-pilot-20261011'
OUTPUT = ROOT/'artifacts/paired_midpoint_barrier_offline_20261012'


class StubEnvironment:
    def __init__(self):
        self.paused = set()
        self.events = []
        self.fail_resume = None

    async def _pause_branch_parent(self, container):
        self.paused.add(container)
        self.events.append(('pause', container))

    async def _unpause_branch_parent(self, container):
        if container==self.fail_resume:
            raise RuntimeError('Injected native resume control failure')
        self.paused.discard(container)
        self.events.append(('unpause', container))


async def setup(saved, name):
    branches = SimpleNamespace(branch_containers=['stub-primary', 'stub-secondary'])
    environment = StubEnvironment()
    actors = [actor(0, 8192), actor(0, 8192)]
    for role, branch in enumerate(actors):
        branch._branches = branches
        branch._environment = environment
        branch.logs_dir = OUTPUT/name/str(role)/'agent'
        branch.logs_dir.parent.mkdir(parents=True, exist_ok=True)
    head = head_module.HeadBarrier(*actors)
    raw = [native_response(saved['head_records'][str(i)]['response']) for i in [0, 1]]
    for role, branch in enumerate(actors):
        branch.returned_budget.charge(saved['head_records'][str(role)]['cost'])
    returned = await asyncio.gather(*(head.arrive(i, raw[i]) for i in [0, 1]))
    assert all(returned[i] is raw[i] for i in [0, 1])
    midpoint = mid_module.MidpointBarrier(*actors)
    midpoint.initialize()
    return actors, environment, midpoint


async def main():
    saved = json.loads((SOURCE/'collection.json').read_text())
    history = [turn(r) for r in json.loads((SOURCE/'secondary/public-history.json').read_text())]
    index = next(i for i in range(len(history)) if module.action_counts(history[:i])[0]==4)
    state = SimpleNamespace(turns=history[:index], partial=None)
    response = history[index].response
    chat = SimpleNamespace(messages=[dict(role='user', content='Public replay fixture')])
    actors, env, mid = await setup(saved, 'committed')
    baseline_used = list(mid.initial_used)
    # Synthetic charges exercise the NEW budget law; these are deliberately not
    # claimed to reconstruct old midpoint resource counters or policy samples.
    bridge_cost = [1024, 2304]
    for branch, cost in zip(actors, bridge_cost):
        assert branch.returned_budget.allowance(99999)==mid.bridge_cap
        branch.returned_budget.charge(cost)
    first = asyncio.create_task(mid.arrive(0, state, chat, history[index].input_prompt, response, False))
    for _ in range(100):
        if 0 in mid.arrivals:break
        if first.done():await first
        await asyncio.sleep(0)
    assert not first.done() and env.paused=={'stub-primary'}
    second = asyncio.create_task(mid.arrive(1, state, chat, history[index].input_prompt, response, False))
    values = await asyncio.gather(first, second)
    assert all(value is response for value in values)
    assert mid.committed and not env.paused
    assert actors[0].collection['midpoint_all_owned_containers_resumed'] is True
    common_b = mid.b0-sum(bridge_cost)
    assert common_b>0
    for role, branch in enumerate(actors):
        assert branch.returned_budget.used==baseline_used[role]+bridge_cost[role]
        assert branch.returned_budget.limit-branch.returned_budget.used==common_b
    for role in [0, 1]:
        record = json.loads((actors[0].logs_dir.parent/f'midpoint-prefix-{role}.json').read_text())
        assert record['input_public_history']==module.public_history(history[:index])
        assert record['current_raw_response']==module.response_record(response)
        assert record['native_container_paused'] and not record['hidden_verifier_read']
    ceiling = saved['prefix_used_tokens']+sum(h['cost'] for h in saved['head_records'].values())+sum(bridge_cost)+common_b
    assert ceiling==8192
    actors, env2, missing = await setup(saved, 'missing')
    actors[0].returned_budget.charge(100)
    waiting = asyncio.create_task(missing.arrive(0, state, chat, 'public', response, False))
    for _ in range(100):
        if 0 in missing.arrivals:break
        if waiting.done():await waiting
        await asyncio.sleep(0)
    missing.fail(1, TotalDecodeExhausted('Native terminal before midpoint'))
    try:
        await waiting
    except TotalDecodeExhausted:
        pass
    else:
        raise AssertionError('Missing peer did not wake waiter')
    assert not env2.paused and actors[0].returned_budget.used==missing.initial_used[0]+100
    actors, env3, canceled = await setup(saved, 'canceled')
    task = asyncio.create_task(canceled.arrive(0, state, chat, 'public', response, False))
    await asyncio.sleep(0)
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass
    assert canceled.error is not None and not env3.paused
    actors, env4, exhausted = await setup(saved, 'bridge_exhausted')
    actors[0].returned_budget.charge(exhausted.bridge_cap)
    try:
        actors[0].returned_budget.allowance(1)
    except TotalDecodeExhausted:
        pass
    else:
        raise AssertionError('Preallocated bridge quota did not bind')
    assert actors[0].returned_budget.used==exhausted.initial_used[0]+exhausted.bridge_cap
    actors, env5, restore_failure = await setup(saved, 'resume_failed')
    env5.fail_resume = 'stub-primary'
    result = await asyncio.gather(*(restore_failure.arrive(i, state, chat, 'public', response, False)
                                    for i in [0,1]), return_exceptions=True)
    assert any(isinstance(value, RuntimeError) for value in result)
    assert restore_failure.committed and restore_failure.error is not None
    assert actors[0].collection['midpoint_status']=='invalid_after_commit'
    assert actors[0].collection['midpoint_all_owned_containers_resumed'] is False
    assert actors[0].collection['fit_allowed'] is False
    # This real OLD replay point is not eligible under the new capped proposal.
    old = json.loads((ROOT/'artifacts/actual_pre_tool_value_telemetry_readback_20261012.json').read_text())
    pairs = {(r['role'], r['boundary']):r for r in old['records']}
    old_b0 = pairs[0, 0]['budget']['remaining']
    old_d = [pairs[i, 4]['budget']['used']-pairs[i, 0]['budget']['used'] for i in [0,1]]
    assert old_d==[3809, 2681] and old_d[0]>old_b0//2
    report = dict(passed=True, actor_calls=0, model_calls=0, VM_calls=0,
        actual_archived_raw_response_source=str(SOURCE/'secondary/public-history.json'),
        resource_charges_are_declared_synthetic_fixtures=True,
        raw_response_object_unchanged=True, first_arrival_waits_with_container_paused=True,
        both_arrivals_restore_stub_containers=True, missing_peer_released_and_restored=True,
        cancellation_restores_stub_container=True, bridge_quota_binds_without_counter_reset=True,
        post_commit_resume_failure_persistently_invalidates_pair=True,
        unequal_bridge_costs=bridge_cost, common_midpoint_b=common_b, selected_tail_total_ceiling=ceiling,
        old_f8_not_eligible=dict(b0=old_b0, observed_d=old_d, new_cap=old_b0//2, retrofitted_label=False),
        new_proposal_changes_explicit=True, heldout_read=False,
        native_container_state_or_runtime_verified=False, live_selector_deployed=False,
        scope='Offline accounting/synchronization and actual native response serialization; no new native actor, VM or policy-equivalence claim')
    path=ROOT/'artifacts/paired_midpoint_barrier_offline_20261012.json'
    path.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(dict(passed=True, output=str(path), common_midpoint_b=common_b)))


if __name__=='__main__':
    asyncio.run(main())
