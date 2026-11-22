"""Choose a host and reserve one shared slot before dispatching a model reply."""
import asyncio
from collections import Counter
import json
from pathlib import Path
import uuid
import time

REGISTRY = Path('/tmp/power_agent_actor_reservations_round348.json')


def ranked_available(backends, occupied, local, cap, offset=0):
    rotated = backends[offset % len(backends):] + backends[:offset % len(backends)] if backends else []
    order = {host: index for index, host in enumerate(rotated)}
    return sorted((host for host in backends
        if occupied.get(host, 0) < cap and local.get(host, 0) < cap),
        key=lambda host: (occupied.get(host, 0), local.get(host, 0), order[host]))


def install(gateway):
    from scripts.shared_endpoint_actor_reservations import acquire, release
    transport = gateway.transport
    # Charge only actual HTTP generation, after prompt tokenization. The inner
    # legacy reservation is disabled so each physical call is charged once.
    gateway.JOB['shared_physical_slots'] = False
    original_physical = gateway.core.physical
    turns = 0
    cached_occupied = Counter()
    last_refresh = 0.

    async def claim_slot(host, job):
        # flock and registry writes must not pause HTTP response processing.
        pending = asyncio.create_task(asyncio.to_thread(
            acquire, host, 1, job, 'tb21-native-request348'))
        try:
            return await asyncio.shield(pending)
        except asyncio.CancelledError:
            abandoned = await pending
            if abandoned is not None:
                await asyncio.to_thread(release, abandoned['token'], 'cancelled_during_admission')
            raise

    async def acquire_backend(arm):
        nonlocal turns
        async with transport.backend_condition:
            while True:
                hosts = ranked_available(transport.ready_backends(), {},
                    transport.backend_active, transport.CAP_PER_BACKEND, turns)
                if hosts:
                    host = hosts[0]
                    transport.backend_active[host] = transport.backend_active.get(host, 0) + 1
                    transport.backend_peak[host] = max(transport.backend_peak.get(host, 0),
                                                        transport.backend_active[host])
                    turns += 1
                    return host
                await transport.backend_condition.wait()

    async def physical(client, path, payload, audit):
        nonlocal turns, cached_occupied, last_refresh
        claim = None
        while True:
            if time.monotonic() - last_refresh >= .1:
                data = json.loads(REGISTRY.read_text()) if REGISTRY.exists() else {'reservations': []}
                cached_occupied = Counter()
                for row in data['reservations']:
                    cached_occupied['http://' + row['endpoint']] += row['slots']
                last_refresh = time.monotonic()
            for host in ranked_available(transport.ready_backends(), cached_occupied, {}, 12, turns):
                claim = await claim_slot(host, gateway.JOB['id'] + ':elastic441:' + uuid.uuid4().hex)
                if claim is not None:
                    cached_occupied[host] += 1
                    turns += 1
                    break
            if claim is not None:
                break
            await asyncio.sleep(.1)
        token = transport.backend_context.set(claim['api_base'])
        try:
            return await original_physical(client, path, payload, audit)
        finally:
            transport.backend_context.reset(token)
            await asyncio.to_thread(release, claim['token'], 'elastic_physical_request_completed_or_failed')
            cached_occupied[claim['api_base']] = max(0, cached_occupied[claim['api_base']] - 1)

    async def release_backend(host):
        async with transport.backend_condition:
            transport.backend_active[host] -= 1
            transport.backend_condition.notify_all()

    transport.acquire_backend = acquire_backend
    transport.release_backend = release_backend
    gateway.core.physical = physical
