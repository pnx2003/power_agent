"""Serve the unchanged runtime archives through the VM's download tunnel."""
from http.server import ThreadingHTTPServer
from pathlib import Path
import shutil
import json
import sys
from urllib.parse import urlsplit

sys.path.insert(0, '/cpfs01/pnx/power_agent')
from scripts.skillsbench_retry_download_front_round320 import RetryProxy

ROOT = Path('/cpfs01/pnx/power_agent/artifacts/skillsbench_official_round312_20261019')
ASSETS = {
    'verifier-tools.tar.gz': ROOT/'runtime/verifier-tools.tar.gz',
    'runtime.tar.gz': ROOT/'runtime.tar.gz',
    'tasks_repair_round320.tar.gz': ROOT/'tasks_repair_round320.tar.gz',
    'official_agent_runtime_round320.tar.gz': ROOT/'official_agent_runtime_round320.tar.gz',
}
PUBLIC = ROOT/'public_downloads_round390'
if (PUBLIC/'manifest.json').exists():
    ASSETS.update({name: PUBLIC/filename for name, filename in
                   json.loads((PUBLIC/'manifest.json').read_text()).items()})


class RuntimeProxy(RetryProxy):
    def forward(self):
        url = urlsplit(self.path)
        if url.hostname != 'skillsbench-runtime.local':
            return super().forward()
        path = ASSETS.get(url.path.lstrip('/'))
        if path is None or self.command not in ('GET', 'HEAD'):
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header('Content-Length', str(path.stat().st_size))
        self.send_header('Content-Type', 'application/octet-stream')
        self.end_headers()
        if self.command == 'GET':
            with path.open('rb') as source:
                shutil.copyfileobj(source, self.wfile, 131072)


if __name__ == '__main__':
    ThreadingHTTPServer(('127.0.0.1', 18844), RuntimeProxy).serve_forever()
