"""Bound physical generation requests while environment preparation runs ahead."""
import asyncio
from contextlib import asynccontextmanager

from scripts.shared_endpoint_actor_reservations import acquire,release


@asynccontextmanager
async def native_request_slot(endpoint,trial,serial):
    claim=None
    try:
        while claim is None:
            claim=acquire(endpoint,1,f'{trial}-rpc{serial}','tb21-native-request348')
            if claim is None:await asyncio.sleep(.05)
        yield
    finally:
        if claim is not None:release(claim['token'],'physical_request_completed_or_failed')
