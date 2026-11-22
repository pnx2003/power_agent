"""Exercise the cache HTTP and CONNECT routes without a paid upstream proxy."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import socket
import socketserver
import threading

import httpx
from scripts import skillsbench_download_proxy_round320 as cache


class Origin(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200);self.send_header('Content-Length','6');self.end_headers();self.wfile.write(b'direct')
    def log_message(self,*args):pass


class Echo(socketserver.BaseRequestHandler):
    def handle(self):
        self.request.sendall(self.request.recv(10))


def test_http_download_ignores_environment_proxy(monkeypatch):
    monkeypatch.setenv('http_proxy','http://127.0.0.1:1')
    monkeypatch.setenv('https_proxy','http://127.0.0.1:1')
    origin=ThreadingHTTPServer(('127.0.0.1',0),Origin)
    proxy=ThreadingHTTPServer(('127.0.0.1',0),cache.Proxy)
    for s in [origin,proxy]:s.daemon_threads=True;threading.Thread(target=s.serve_forever,daemon=True).start()
    try:
        with httpx.Client(proxy=f'http://127.0.0.1:{proxy.server_port}',trust_env=False,timeout=3) as c:
            r=c.get(f'http://127.0.0.1:{origin.server_port}/file')
            assert r.status_code==200 and r.content==b'direct'
    finally:
        for s in [proxy,origin]:s.shutdown();s.server_close()


def test_connect_tunnel_reaches_destination_directly(monkeypatch):
    monkeypatch.setattr(cache,'UPSTREAM',None)
    origin=socketserver.ThreadingTCPServer(('127.0.0.1',0),Echo)
    proxy=ThreadingHTTPServer(('127.0.0.1',0),cache.Proxy)
    for s in [origin,proxy]:s.daemon_threads=True;threading.Thread(target=s.serve_forever,daemon=True).start()
    try:
        with socket.create_connection(('127.0.0.1',proxy.server_port),timeout=3) as c:
            endpoint=f'127.0.0.1:{origin.server_address[1]}'
            c.sendall(f'CONNECT {endpoint} HTTP/1.1\r\nHost: {endpoint}\r\n\r\n'.encode())
            header=b''
            while not header.endswith(b'\r\n\r\n'):header+=c.recv(1)
            assert b' 200 ' in header.split(b'\r\n')[0]
            c.sendall(b'PING');assert c.recv(4)==b'PING'
    finally:
        for s in [proxy,origin]:s.shutdown();s.server_close()
