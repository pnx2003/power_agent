"""Same hybrid actor and tests, with grader caches transferred after the actor."""
from pathlib import Path
from scripts.hybrid_environment_round295 import HybridExperimentEnvironment

class CachedHybridRefillEnvironment(HybridExperimentEnvironment):
    async def prepare_verifier(self):
        if self.infrastructure_task in {'pytorch-model-cli','reshard-c4-data'}:
            archive=Path('/cpfs01/pnx/power_agent/artifacts/hybrid_missing_refill_round302_20261018/grader-cache.tar.gz')
            await self.upload_file(archive,'/tmp/round302-grader-cache.tar.gz')
            command='mkdir -p /root/.cache/uv /app/data && tar -xzf /tmp/round302-grader-cache.tar.gz -C / && rm /tmp/round302-grader-cache.tar.gz'
            result=await self.exec(command,user='root',timeout_sec=300)
            if result.return_code:raise RuntimeError('Could not restore public grader dependency cache')
            self.record('grader-cache-round302.json',dict(injected_after_actor=True,source='grader_cache_round294_20261018',public_mnist_only=True,official_tests_unchanged=True))
        await super().prepare_verifier()
