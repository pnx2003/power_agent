"""Use the completed paper runs' TB setup, with a file-transport repair only."""
from power_agent.tb21_cached_image_round396 import PreloadedTerminalEnvironment
from power_agent.tb21_cache_transport_round448 import CacheTransport
from scripts.hybrid_refill_environment_round302 import CachedHybridRefillEnvironment


class VerifierDependencies:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        from scripts.infra_support_round289 import BOOTSTRAP_TASKS
        BOOTSTRAP_TASKS.update({'pytorch-model-recovery',
                                'torch-pipeline-parallelism', 'torch-tensor-parallelism', 'mteb-retrieve'})

    _prepare_dependency_cache535 = CacheTransport._prepare_dependency_cache535

    async def exec(self, command, *args, **kwargs):
        if getattr(self, '_verifier_mirror615', False):
            kwargs['env'] = dict(kwargs.get('env') or {}, UV_INDEX_URL='https://mirrors.aliyun.com/pypi/simple')
        return await super().exec(command, *args, **kwargs)

    async def _exec_background(self, command, *args, **kwargs):
        if getattr(self, '_verifier_mirror615', False):
            kwargs['env'] = dict(kwargs.get('env') or {}, UV_INDEX_URL='https://mirrors.aliyun.com/pypi/simple')
        return await super()._exec_background(command, *args, **kwargs)

    async def prepare_verifier(self):
        if self.infrastructure_task == 'reshard-c4-data':
            # The existing cache was resolved against this index. Using the
            # default index misses those cache entries and stalls on pyarrow.
            self._verifier_mirror615 = True
            self.record('verifier-mirror615.json', dict(
                index='https://mirrors.aliyun.com/pypi/simple', applied_after_actor=True,
                original_package_pins=True, original_test_script=True,
                reason='Reuse the offline-validated public grader cache instead of downloading pyarrow again.'))
        if self.infrastructure_task in {'pytorch-model-recovery',
                                       'torch-pipeline-parallelism', 'torch-tensor-parallelism', 'mteb-retrieve'}:
            await self._prepare_dependency_cache535()
        await super().prepare_verifier()


class PriorPreloadedEnvironment(VerifierDependencies, PreloadedTerminalEnvironment):
    # Preserve the old start, Python injection, and verifier preparation.
    # Only replace the currently failing SDK bulk-file transport.
    _upload_to_vm = CacheTransport._upload_to_vm
    _upload_control_chunks = CacheTransport._upload_control_chunks
    _upload_large_cache = CacheTransport._upload_large_cache


class PriorCachedEnvironment(VerifierDependencies, CachedHybridRefillEnvironment):
    _upload_to_vm = CacheTransport._upload_to_vm
    _upload_control_chunks = CacheTransport._upload_control_chunks
    _upload_large_cache = CacheTransport._upload_large_cache
