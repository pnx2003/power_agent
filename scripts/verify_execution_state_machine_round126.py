"""Exercise the actual sampling controller with deterministic local transitions."""
import asyncio
import json
from pathlib import Path
import random
import sys
from types import MethodType, SimpleNamespace

ROOT = Path('/cpfs01/pnx/power_agent')
sys.path[:0] = [str(ROOT), '/cpfs01/pnx/terminal-bench-2-1']
from power_agent.execution_branch_sampling_round126 import ExecutionBranchAgent


class Environment:
    def __init__(self):
        self.paused = set()

    async def _pause_branch_parent(self, name):
        self.paused.add(name)

    async def _unpause_branch_parent(self, name):
        self.paused.discard(name)


class ProbeView:
    def __init__(self, score, valid=True):
        self.score, self.valid = score, valid

    async def exec(self, command, **kwargs):
        text = 'ROUND126_PUBLIC_PROBE=' + json.dumps(dict(score=self.score, checks={'semantic_check': bool(self.score)}))
        return SimpleNamespace(stdout=text if self.valid else '', stderr='' if self.valid else 'serialization failure', return_code=0 if self.valid else 1)


async def check(arm, primary_valid=True):
    actor = object.__new__(ExecutionBranchAgent)
    actor.experiment_arm, actor.probe_task, actor.probe_program = arm, 'synthetic', 'pass'
    actor.branch_horizon, actor.resample_beta = 2, 4.
    actor.confidence_power_alpha = 1.01
    actor.branch_records, actor.probe_records = [], []
    actor._max_episodes, actor._stage, actor._rng = 4, 0, random.Random(0)
    actor._environment = Environment()
    checkpoint = SimpleNamespace(image='saved-public-state')
    prefix = [SimpleNamespace(sample_id=i, terminal=False, pending_completion_after=False,
                              observation='public state', terminal_output='public state') for i in [1, 2]]
    actor._retained = SimpleNamespace(turns=prefix)
    actor._retained_checkpoints, actor._retained_index = [checkpoint] * 3, 0
    branches = SimpleNamespace(branch_containers=['primary', 'alternate'])
    primary = SimpleNamespace(environment=ProbeView(0., primary_valid), slot=0)
    alternate = SimpleNamespace(environment=ProbeView(1.), slot=1)
    events, extensions = [], []

    def event(self, event, **values):
        events.append(dict(type=event, **values))

    def retain(self, turns, checkpoints, index):
        self._retained = SimpleNamespace(turns=list(turns))
        self._retained_checkpoints, self._retained_index = list(checkpoints), index

    async def extend(self, turns, checkpoints, horizon, index, session, root_chat, root_prompt, seed, responses, retain):
        extensions.append(index)
        result = list(turns)
        for i in range(len(turns), horizon):
            result.append(SimpleNamespace(sample_id=100 * (index + 1) + i,
                terminal=i == horizon - 1, pending_completion_after=False,
                base_logprobs=[-1.] if index == 0 else [-1000.],
                observation='executed output', terminal_output='executed output'))
        saved = list(checkpoints) + [checkpoint] * (horizon - len(turns))
        if retain:
            self._retain(result, saved, index)
        return result, saved

    async def fork(self, *args):
        return alternate

    actor._event = MethodType(event, actor)
    actor._retain = MethodType(retain, actor)
    actor._extend_saved = MethodType(extend, actor)
    actor._fork_checkpoint = MethodType(fork, actor)
    actor._seed = lambda *args: 126
    actor._require_sampling_budget = lambda *args: None
    await actor._search_saved(branches, None, 'original task', 'host', primary, [])
    expected = 0 if arm in ('public_feedback', 'confidence_power') or not primary_valid else 1
    assert actor._retained_index == expected
    assert actor.branch_records[0]['selected'] == expected
    assert extensions == ([0] if arm == 'public_feedback' else [0, 1])
    assert 'Independent public-input check' in actor._retained.turns[-1].observation
    if arm != 'public_feedback':
        assert any(e['type'] == 'executed_branch_selected' for e in events)
        assert branches.branch_containers[expected] not in actor._environment.paused
    return dict(arm=arm, primary_valid=primary_valid, selected=expected,
                extensions=extensions, passed=True)


async def main():
    cases = [await check(arm) for arm in ['public_feedback', 'execution_branch', 'execution_best2', 'confidence_power']]
    cases.append(await check('execution_branch', primary_valid=False))
    result = dict(passed=True, cases=cases, model_calls=0, VM_calls=0,
                  scope='Actual _search_saved and _probe implementations; deterministic simulated terminal transitions.')
    (ROOT / 'artifacts/execution_state_machine_regression_round126_20261015.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    asyncio.run(main())
