"""Ordinary Terminus2 with the loss ablation's shared wall-clock budget."""

import asyncio
import time

from harbor.agents.terminus_2.terminus_2 import Terminus2

from power_agent.artifact_mcmc_power import SamplingBudgetExhausted


class BudgetedTerminus2(Terminus2):
    def __init__(self, *args, sampling_budget_sec=13800,
                 sampling_boundary_reserve_sec=120, **kwargs):
        super().__init__(*args, **kwargs)
        self._sampling_budget_sec = float(sampling_budget_sec)
        self._sampling_boundary_reserve_sec = float(sampling_boundary_reserve_sec)
        if not 0 <= self._sampling_boundary_reserve_sec < self._sampling_budget_sec:
            raise ValueError('reserve must be in [0, sampling_budget_sec)')

    def version(self):
        return '2026.09.08.1'

    def _check_budget(self):
        if time.monotonic() >= self._sampling_deadline:
            raise SamplingBudgetExhausted('ordinary_agent_boundary')

    async def _handle_llm_interaction(self, *args, **kwargs):
        self._check_budget()
        self._model_calls += 1
        return await super()._handle_llm_interaction(*args, **kwargs)

    async def _execute_commands(self, commands, session):
        self._check_budget()
        started = time.monotonic()
        self._tool_commands += len(commands)
        try:
            return await super()._execute_commands(commands, session)
        finally:
            self._tool_seconds += time.monotonic() - started

    async def _run_agent_loop(self, *args, **kwargs):
        self._model_calls = self._tool_commands = 0
        self._tool_seconds = 0.0
        self._stop_reason = 'completed'
        self._sampling_deadline = (time.monotonic() + self._sampling_budget_sec
                                   - self._sampling_boundary_reserve_sec)
        timer = asyncio.timeout(self._sampling_budget_sec)
        try:
            async with timer:
                await super()._run_agent_loop(*args, **kwargs)
        except SamplingBudgetExhausted:
            self._stop_reason = 'SamplingBudgetExhausted'
        except TimeoutError:
            if not timer.expired():
                raise
            self._stop_reason = 'TimeoutError'

    async def run(self, instruction, environment, context):
        try:
            await super().run(instruction, environment, context)
        finally:
            context.metadata = dict(context.metadata or {})
            context.metadata['loss_ablation_budget'] = dict(
                stop_reason=getattr(self, '_stop_reason', 'not_started'),
                sampling_budget_sec=self._sampling_budget_sec,
                sampling_boundary_reserve_sec=self._sampling_boundary_reserve_sec,
                model_calls=getattr(self, '_model_calls', 0),
                tool_commands=getattr(self, '_tool_commands', 0),
                tool_seconds=getattr(self, '_tool_seconds', 0.0),
            )
