"""Restart only the stuck task-image build, retaining public dependency cache."""
import json
import os
from pathlib import Path
import runpy
import shutil
import signal
import time

environment = Path('/tmp/skillsbench-official/tasks/python-scala-translation/environment')
cache = Path('/proc/15631/root/root/.cache/coursier')
if cache.exists():
    shutil.copytree(cache, environment / '.coursier-cache546', dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('*.lock', '*.part', '*.tmp'))
    dockerfile = environment / 'Dockerfile'
    text = dockerfile.read_text()
    if 'COPY .coursier-cache546' not in text:
        text = text.replace('RUN curl -fL https://github.com/coursier/',
            'COPY .coursier-cache546 /root/.cache/coursier\nRUN curl -fL https://github.com/coursier/')
        dockerfile.write_text(text)
    for path in [environment / '.dockerignore', environment / 'Dockerfile.dockerignore']:
        if path.exists():
            path.write_text(path.read_text() + '\n!.coursier-cache546/**\n')
    print('Preserved public dependency cache', flush=True)
old = Path('/proc/8997/cmdline')
if old.exists() and b'local/skillsbench-prepared425-python-scala-translation:latest' in old.read_bytes():
    os.kill(8997, signal.SIGTERM)
for _ in range(60):
    if not Path('/proc/8996').exists():
        break
    time.sleep(1)
print('Starting patched environment build', flush=True)
module = runpy.run_path('/tmp/skillsbench-official/prewarm425.py')
code = module['prewarm'](environment)
print(json.dumps(dict(build_returncode=code)), flush=True)
