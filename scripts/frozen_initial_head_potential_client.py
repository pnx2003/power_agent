"""Standard-library async adapter to the separate frozen local encoder."""
import asyncio
import json
import socket
import time

DEFAULT_SOCKET='/tmp/power-agent-initial-head-potential-round26.sock'


def request_score(payload,socket_path=DEFAULT_SOCKET,timeout=30):
    started=time.perf_counter()
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM)as client:
        client.settimeout(timeout)
        client.connect(socket_path)
        client.sendall((json.dumps(payload,ensure_ascii=False)+'\n').encode())
        with client.makefile('rb')as stream:result=json.loads(stream.readline())
    if 'error'in result:raise RuntimeError(result['error'])
    result['client_elapsed_seconds']=time.perf_counter()-started
    return result


async def async_request_score(payload,socket_path=DEFAULT_SOCKET,timeout=30):
    # Cancellation does not erase a request already running in the service.
    # Service ledger retains its usage even when caller's actor stops.
    return await asyncio.to_thread(request_score,payload,socket_path,timeout)
