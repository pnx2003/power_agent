"""Async host adapter around the unmodified official Sentry implementation.

Source: third_party/paper_baselines_round400/Sentry (MIT), paper 2610.02994.
Only the async transport and benchmark cycle conversion are implemented here.
"""
from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, replace
from pathlib import Path
import sys

UPSTREAM = Path(__file__).resolve().parents[1] / 'third_party/paper_baselines_round400/Sentry'
sys.path.insert(0, str(UPSTREAM))
from Sentry import SentryRunner, SentryConfig, agent_step_from_parts
from Sentry.config import PlaybookConfig
from Sentry.playbook import PlaybookManager


@dataclass
class Cycle:
    reasoning: str
    action: object
    observation: object
    parsed_ok: bool = True
    schema_valid: bool = True
    accepted: bool = True


class Playbook:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        config = SentryConfig.from_yaml(UPSTREAM / 'configs/paper.yaml')
        self.manager = PlaybookManager(PlaybookConfig(persist_path=str(self.path)), config.retrieval)
        if self.path.exists():
            self.manager.load()


class Sentry:
    def __init__(self, objective, schema, playbook, call, emit=lambda event: None):
        self.objective, self.schema, self.playbook = objective, schema, playbook
        self.call, self.emit = call, emit
        self.turn = 0
        self._loop = None
        self._inflight = None
        config = SentryConfig.from_yaml(UPSTREAM / 'configs/paper.yaml')
        config = replace(config, playbook=PlaybookConfig(persist_path=str(playbook.path)))

        def model(prompt, **decoding):
            role = ('verifier' if prompt.startswith('[SENTRY ESCAPE VERIFIER]') else
                    'playbook_update' if prompt.startswith('[SENTRY PLAYBOOK UPDATE]') else 'detector')
            async def perform():
                data = await self.call(dict(messages=[dict(role='user', content=prompt)],
                    chat_template_kwargs=dict(enable_thinking=False), **decoding), role)
                self.emit(dict(component=role, step=self.turn, usage=data.get('usage', {})))
                return data
            self._inflight = asyncio.run_coroutine_threadsafe(perform(), self._loop)
            try:
                return self._inflight.result()
            finally:
                self._inflight = None

        self.runner = SentryRunner(model=model, config=config, capture_runtime_events=True)
        self.runner.guard.playbook = playbook.manager
        self.runner.start_task(objective=objective, action_schema=json.dumps(schema, ensure_ascii=False))

    @property
    def pending(self):
        guard = self.runner.guard
        return [event for event in (guard.active_rescue_event, guard._pending_soft_event) if event is not None]

    async def observe(self, cycle, terminal=False):
        self._loop = asyncio.get_running_loop()
        step = agent_step_from_parts(step_id=self.turn, reasoning=cycle.reasoning,
            raw_action=json.dumps(cycle.action, ensure_ascii=False),
            observation=json.dumps(cycle.observation, ensure_ascii=False),
            parsed_ok=cycle.parsed_ok, schema_valid=cycle.schema_valid,
            accepted_by_environment=cycle.accepted,
            parser_error=None if cycle.parsed_ok else 'The benchmark parser rejected this action.',
            schema_error=None if cycle.schema_valid else 'The supplied action schema rejected this action.')
        self.turn += 1
        try:
            repair = await asyncio.to_thread(self.runner.step, step, terminal=terminal)
            return repair.prompt_text if repair else None
        except asyncio.CancelledError:
            if self._inflight is not None:
                self._inflight.cancel()
            raise
        finally:
            for event in self.runner.guard.drain_runtime_events():
                self.emit(dict(component='official_sentry', event=event))

    async def hard_repair(self, invalid_action, schema_error):
        return await self.observe(Cycle('', invalid_action, schema_error,
                                       parsed_ok=False, schema_valid=False, accepted=False))

    async def finalize(self):
        await asyncio.to_thread(self.runner.finalize)
        for event in self.runner.guard.drain_runtime_events():
            self.emit(dict(component='official_sentry', event=event))
