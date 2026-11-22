"""Keep recorded-trajectory publication from starving the VM keepalive loop.

The sampler and policy are inherited unchanged. Only publication scheduling and
the repeated diagnostic ATIF writes change; the final full writer is unchanged.
"""
import asyncio
from power_agent.practical_experience_mh import PracticalExperienceMH


class PublicationFriendlyExperienceMH(PracticalExperienceMH):
    def _dump_trajectory(self):
        if getattr(self, '_publishing', False) or getattr(self, '_publication_dump_pending', False):
            self._publication_dump_pending = True
            self._publication_redundant_dumps_skipped = getattr(self, '_publication_redundant_dumps_skipped', 0) + 1
            return
        return super()._dump_trajectory()

    async def _handle_llm_interaction(self, *args, **kwargs):
        if getattr(self, '_publishing', False):
            # Recorded handlers return immediately: awaiting them alone does
            # not yield to the owning environment's keepalive task.
            await asyncio.sleep(0)
        return await super()._handle_llm_interaction(*args, **kwargs)

    async def _flush_recorded_publication(self):
        if getattr(self, '_publication_dump_pending', False):
            # The original run has stopped mutating trajectory/context here.
            # Await the one original writer before Harbor proceeds to scoring.
            await asyncio.to_thread(super()._dump_trajectory)
            self._publication_dump_pending = False

    async def run(self, instruction, environment, context):
        self._publication_dump_pending = False
        self._publication_redundant_dumps_skipped = 0
        try:
            return await super().run(instruction, environment, context)
        finally:
            await self._flush_recorded_publication()
