"""Transfer the unchanged TB Python cache through bounded control-plane chunks."""
import asyncio
import base64
import fcntl
import gzip
import shlex
import shutil
import tarfile
from pathlib import Path

from power_agent.tb21_cached_image_round396 import PreloadedTerminalEnvironment
from scripts.hybrid_refill_environment_round302 import CachedHybridRefillEnvironment

CACHE = Path('/cpfs01/pnx/terminal-bench-2-1/pnx/cache/cpython-3.13.9-linux-x86_64-gnu')
ARCHIVE = Path('/cpfs01/pnx/power_agent/artifacts/tb_cache_transport_round448/cpython-3.13.9.tar.gz')
CHUNK_BYTES = 384 * 1024
HEAVY_VERIFIERS = {'mteb-retrieve', 'pytorch-model-recovery',
                   'torch-pipeline-parallelism', 'torch-tensor-parallelism'}


def prepare_archive():
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    with ARCHIVE.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not ARCHIVE.exists():
            partial = ARCHIVE.with_suffix('.partial')
            with tarfile.open(partial, 'w:gz', compresslevel=1) as archive:
                archive.add(CACHE, arcname=CACHE.name)
            partial.replace(ARCHIVE)
    return ARCHIVE


def compress_transport(path):
    path = Path(path)
    stat = path.stat()
    folder = ARCHIVE.parent / 'compressed_transport'
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f'{stat.st_ino}-{stat.st_size}-{stat.st_mtime_ns}.gz'
    with target.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not target.exists():
            partial = target.with_suffix('.partial')
            with path.open('rb') as source, gzip.open(partial, 'wb', compresslevel=1) as output:
                shutil.copyfileobj(source, output)
            partial.replace(target)
    return target


class CacheTransport:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # These four scripts were missing from the existing dependency-only
        # preparation hook. Installing multi-GB wheels consumed test timeouts.
        from scripts.infra_support_round289 import BOOTSTRAP_TASKS
        BOOTSTRAP_TASKS.update(HEAVY_VERIFIERS)

    async def _upload_to_vm(self, local_path, vm_path):
        # Large task-image archives retain the existing image relay. The cached
        # VM image avoids that relay for the 83 available published task images.
        source = Path(local_path)
        if source.stat().st_size > 8 * 1024 * 1024 and source.suffix not in {'.gz', '.xz', '.zip', '.zst'}:
            compressed = await asyncio.to_thread(compress_transport, source)
            remote = vm_path + '.transport.gz'
            await self._upload_control_chunks(compressed, remote)
            result = await self._vm_exec('gzip -dc ' + shlex.quote(remote) + ' > ' + shlex.quote(vm_path)
                + ' && test "$(wc -c < ' + shlex.quote(vm_path) + ')" -eq ' + str(source.stat().st_size)
                + ' && rm -f ' + shlex.quote(remote), timeout_sec=90)
            if result.return_code:
                raise RuntimeError('Compressed TB cache transport decode failed')
            self.logger.info(f'[round451] identical {source.name} restored; transferred {compressed.stat().st_size} instead of {source.stat().st_size} bytes')
            return
        # The 53 MB uv executable and 47 MB Python runtime are ordinary
        # bootstrap files. SDK object-store uploads fail on these VMs; use the
        # working control plane rather than retrying whole fresh environments.
        if source.stat().st_size > 64 * 1024 * 1024:
            await self._upload_large_cache(local_path, vm_path)
            return
        await self._upload_control_chunks(source, vm_path)

    async def _upload_large_cache(self, local_path, vm_path):
        def split():
            source = Path(local_path)
            stat = source.stat()
            folder = ARCHIVE.parent / 'sdk_parts64' / f'{stat.st_ino}-{stat.st_size}-{stat.st_mtime_ns}'
            folder.mkdir(parents=True, exist_ok=True)
            parts = []
            with (folder / 'prepare.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                with source.open('rb') as stream:
                    while block := stream.read(64 * 1024 * 1024):
                        path = folder / f'part_{len(parts):03d}'
                        if not path.exists() or path.stat().st_size != len(block):
                            path.write_bytes(block)
                        parts.append(path)
            return parts
        parts = await asyncio.to_thread(split)
        slots = asyncio.Semaphore(3)
        async def upload(index, path):
            async with slots:
                for attempt in range(2):
                    try:
                        result = await asyncio.to_thread(self._session.file_system.upload_file,
                            local_path=str(path), remote_path=vm_path + f'.part{index:03d}', wait_timeout=900)
                        if result.success:
                            break
                        error = str(result.error_message)
                    except Exception as exc:
                        error = str(exc)
                    if attempt == 1:
                        raise RuntimeError('Verifier cache part transfer did not finish: ' + error[-600:])
                    self.logger.info('[round613] retry failed verifier cache part %d; other parts retained', index)
                    await asyncio.sleep(2)
                self.logger.info('[round546] verifier cache part %d/%d uploaded', index+1, len(parts))
        # Initialize the shared SDK transfer context before concurrent uploads.
        await upload(0, parts[0])
        results = await asyncio.gather(*(upload(i,p) for i,p in enumerate(parts[1:],1)), return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException):
                raise result
        names = ' '.join(shlex.quote(vm_path + f'.part{i:03d}') for i in range(len(parts)))
        result = await self._vm_exec('cat ' + names + ' > ' + shlex.quote(vm_path)
            + ' && test "$(wc -c < ' + shlex.quote(vm_path) + ')" -eq ' + str(Path(local_path).stat().st_size)
            + ' && rm -f ' + names, timeout_sec=180)
        if result.return_code:
            raise RuntimeError('Verifier cache parts could not be assembled')

    async def _upload_control_chunks(self, local_path, vm_path):
        part = vm_path + '.b64'
        count = 0
        index = 0
        # Keep command execution on the API route, but use a fresh HTTP file
        # session for bootstrap bytes. The API route splits every write into
        # 52 KB MQTT messages; a runtime otherwise takes thousands of RPCs.
        if not hasattr(self, '_bootstrap_file_system611'):
            self._bootstrap_file_system611 = self._session.file_system
            client = getattr(self, '_client', None)
            if client is not None:
                try:
                    fresh = await asyncio.to_thread(client.get, self._session.session_id)
                    session = fresh.session
                    if session and session.link_url and session.token:
                        self._bootstrap_file_system611 = session.file_system
                        self.logger.info('[round611] bootstrap files use fresh HTTP session; command route unchanged')
                except Exception:
                    self.logger.info('[round611] HTTP file session unavailable; retaining API file transport')

        async def send(chunk_index, data):
            encoded = base64.b64encode(data).decode('ascii')
            for attempt in range(3):
                try:
                    result = await asyncio.to_thread(self._bootstrap_file_system611.write_file,
                        part + f'.{chunk_index:06d}', encoded)
                    if result.success:
                        return
                    error = result.error_message
                except Exception as exc:
                    error = str(exc)
                self._bootstrap_file_system611 = self._session.file_system
                if attempt == 2:
                    raise RuntimeError('TB cache control-plane upload failed: ' + error)
                self.logger.info(f'[round605] retry chunk {chunk_index}; completed chunks retained')
                await asyncio.sleep(2 * (attempt + 1))

        with Path(local_path).open('rb') as stream:
            # Initialize the SDK transfer context before concurrent writes.
            first = stream.read(CHUNK_BYTES)
            if first:
                await send(0, first)
                count = len(first)
                index = 1
            while True:
                batch = []
                # HTTP writes are independent files. Keep more in flight to
                # hide the measured per-request transfer latency.
                width = 16 if self._bootstrap_file_system611 is not self._session.file_system else 4
                for _ in range(width):
                    data = stream.read(CHUNK_BYTES)
                    if not data:
                        break
                    batch.append((index, data))
                    index += 1
                    count += len(data)
                if not batch:
                    break
                results = await asyncio.gather(*(send(i, data) for i, data in batch),
                                               return_exceptions=True)
                for result in results:
                    if isinstance(result, BaseException):
                        raise result
                self.logger.info(f'[round605] uploaded {Path(local_path).name}: {count} bytes')
        inputs = ' '.join(shlex.quote(part + f'.{i:06d}') for i in range(index))
        result = await self._vm_exec(
            ('cat ' + inputs + ' | base64 -d' if index else 'printf ""')
            + ' > ' + shlex.quote(vm_path)
            + ' && test "$(wc -c < ' + shlex.quote(vm_path) + ')" -eq ' + str(count)
            + (' && rm -f ' + inputs if index else ''), timeout_sec=90)
        if result.return_code:
            raise RuntimeError('TB cache decode/size verification failed')

    async def _inject_cpython(self):
        if self.infrastructure_task in HEAVY_VERIFIERS:
            self.record('cpython-cache-deferred-round449.json', dict(
                phase='deferred_until_after_actor', reason='Python 3.13 is a verifier dependency',
                original_task_image_preserved=True))
            return
        await self._prepare_python_cache()

    async def prepare_verifier(self):
        if self.infrastructure_task in HEAVY_VERIFIERS:
            await self._prepare_python_cache()
            await self._prepare_dependency_cache535()
        await super().prepare_verifier()

    async def _prepare_dependency_cache535(self):
        import json
        # The pinned verifier packages are unchanged; use the measured working
        # mirror in both dependency preparation and the original test script.
        await self._docker_exec_raw("printf '\\nexport UV_INDEX_URL=https://mirrors.aliyun.com/pypi/simple\\n' >> /root/.local/bin/env")
        self.record('verifier-index535.json', dict(index='https://mirrors.aliyun.com/pypi/simple',
            package_pins_unchanged=True, applied_after_agent=True))
        ready = Path('/cpfs01/pnx/power_agent/artifacts/tb_verifier_cache_round535_20261106/ready.json')
        mteb_ready = Path('/cpfs01/pnx/power_agent/artifacts/mteb_verifier_cache_round543_20261107/ready.json')
        if self.infrastructure_task == 'mteb-retrieve' and mteb_ready.exists():
            ready = mteb_ready
        if not ready.exists():
            return
        record = json.loads(ready.read_text())
        archive = Path(record['archive'])
        target = '/root/.cache/uv'
        await self._docker_exec_raw('mkdir -p ' + target)
        await self.upload_file(archive, target + '/.verifier535.tar.gz')
        await self._docker_exec_raw('tar -xzf ' + target + '/.verifier535.tar.gz -C ' + target
            + ' && rm -f ' + target + '/.verifier535.tar.gz')
        self.record('verifier-dependency-cache535.json', dict(
            phase='injected_after_agent', archive_bytes=record['bytes'],
            original_package_pins=True, original_test_script=True,
            offline_validated=record['offline_validated'], agent_timeout_unchanged=True))

    async def _prepare_python_cache(self):
        archive = await asyncio.to_thread(prepare_archive)
        target = '/root/.local/share/uv/python'
        await self.upload_file(archive, target + '/.cpython.tar.gz')
        await self._docker_exec_raw(
            'tar -xzf ' + target + '/.cpython.tar.gz -C ' + target
            + ' && rm -f ' + target + '/.cpython.tar.gz'
            + ' && cd ' + target + ' && ln -sfn ' + CACHE.name
            + ' cpython-3.13-linux-x86_64-gnu'
            + ' && ./' + CACHE.name + '/bin/python3 --version')
        self.record('cpython-cache-transport-round448.json', dict(
            archive_bytes=archive.stat().st_size, transport='control-plane base64 chunks',
            chunk_bytes=CHUNK_BYTES, source=str(CACHE), contents_unchanged=True))
        self.logger.info('[round448] original Python 3.13.9 cache injected')


class CachedTransportEnvironment(CacheTransport, CachedHybridRefillEnvironment):
    pass


class PreloadedTransportEnvironment(CacheTransport, PreloadedTerminalEnvironment):
    pass
