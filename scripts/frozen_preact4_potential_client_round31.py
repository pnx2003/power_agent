"""Standard-library client to a separate, reviewed local GPU2 encoder."""
import asyncio
import json
import socket
import time

DEFAULT_SOCKET='/tmp/power-agent-preaction4-potential-round31.sock'


def request_preact4_score(payload,socket_path=DEFAULT_SOCKET,timeout=30):
    started=time.perf_counter()
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM)as client:
        client.settimeout(timeout);client.connect(socket_path)
        client.sendall((json.dumps(payload,ensure_ascii=False)+'\n').encode())
        with client.makefile('rb')as stream:result=json.loads(stream.readline())
    if 'error'in result:raise RuntimeError(result['error'])
    result['client_elapsed_seconds']=time.perf_counter()-started
    return result


async def async_request_preact4_score(payload,socket_path=DEFAULT_SOCKET,timeout=30):
    # Thread cancellation does not erase a request already received/computing.
    # Service billing persists attempts independently of client delivery.
    return await asyncio.to_thread(request_preact4_score,payload,socket_path,timeout)
