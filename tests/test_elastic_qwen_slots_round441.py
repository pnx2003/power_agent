from power_agent.elastic_qwen_slots_round441 import ranked_available
import asyncio
import threading
from collections import Counter
from contextvars import ContextVar
from types import SimpleNamespace


def test_prefers_idle_physical_host_instead_of_waiting_on_a_full_host():
    hosts = ['local', '153', '154']
    assert ranked_available(hosts, {'local': 12, '153': 8, '154': 1},
                            {'local': 0, '153': 0, '154': 3}, 12) == ['154', '153']


def test_does_not_exceed_shared_or_gateway_host_cap():
    assert ranked_available(['a', 'b'], {'a': 12}, {'b': 12}, 12) == []


def test_equal_hosts_rotate_instead_of_always_choosing_first_host():
    assert ranked_available(['a', 'b', 'c'], {}, {}, 12, 1) == ['b', 'c', 'a']


def test_only_physical_calls_reserve_slots_and_parallel_requests_stay_within_cap(tmp_path, monkeypatch):
    from power_agent import elastic_qwen_slots_round441 as pool
    from scripts import shared_endpoint_actor_reservations as registry
    monkeypatch.setattr(pool, 'REGISTRY', tmp_path / 'registry.json')
    counts, peaks, claims = Counter(), Counter(), {}
    serial = 0

    def acquire(host, slots, job, kind):
        nonlocal serial
        if counts[host] >= 12:
            return None
        serial += 1
        counts[host] += 1
        peaks[host] = max(peaks[host], counts[host])
        claim = dict(token=str(serial), api_base=host)
        claims[claim['token']] = claim
        return claim

    def release(token, reason):
        counts[claims.pop(token)['api_base']] -= 1

    monkeypatch.setattr(registry, 'acquire', acquire)
    monkeypatch.setattr(registry, 'release', release)

    async def exercise():
        transport = SimpleNamespace(backend_condition=asyncio.Condition(),
            backend_active={}, backend_peak={}, CAP_PER_BACKEND=12,
            backend_context=ContextVar('test_backend441', default='http://a:1'),
            ready_backends=lambda: ['http://a:1', 'http://b:2'])

        async def original(client, path, payload, audit):
            assert counts[transport.backend_context.get()] > 0
            await asyncio.sleep(.01)
            return 'ok'

        gateway = SimpleNamespace(transport=transport, JOB=dict(id='test', shared_physical_slots=True),
                                  core=SimpleNamespace(physical=original))
        pool.install(gateway)
        host = await transport.acquire_backend('thought05')
        assert not claims  # Tokenization/preparation does not consume GPU slots.
        await transport.release_backend(host)

        async def one():
            host = await transport.acquire_backend('thought05')
            try:
                assert await gateway.core.physical(None, '/generate', {}, {}) == 'ok'
            finally:
                await transport.release_backend(host)

        await asyncio.gather(*(one() for _ in range(32)))
        assert not claims
        assert all(n == 0 for n in counts.values())
        assert max(peaks.values()) <= 12

    asyncio.run(exercise())


def test_waiting_on_registry_does_not_block_http_and_cancelled_claim_is_released(tmp_path, monkeypatch):
    from power_agent import elastic_qwen_slots_round441 as pool
    from scripts import shared_endpoint_actor_reservations as registry
    monkeypatch.setattr(pool, 'REGISTRY', tmp_path / 'registry.json')
    entered, unlock = threading.Event(), threading.Event()
    released = []

    def acquire(*args):
        entered.set()
        assert unlock.wait(2)
        return dict(token='pending', api_base='http://a:1')

    monkeypatch.setattr(registry, 'acquire', acquire)
    monkeypatch.setattr(registry, 'release', lambda token, reason: released.append(token))

    async def exercise():
        transport = SimpleNamespace(backend_context=ContextVar('cancel_backend441'),
                                    ready_backends=lambda: ['http://a:1'])
        gateway = SimpleNamespace(transport=transport, JOB=dict(id='test'),
                                  core=SimpleNamespace(physical=None))
        pool.install(gateway)
        task = asyncio.create_task(gateway.core.physical(None, '/generate', {}, {}))
        assert await asyncio.to_thread(entered.wait, 1)
        # The event loop can process cancellation while flock is still waiting.
        task.cancel()
        await asyncio.sleep(.01)
        unlock.set()
        try:
            await task
        except asyncio.CancelledError:
            pass
        else:
            raise AssertionError('request should have been cancelled')
        assert released == ['pending']

    asyncio.run(exercise())
