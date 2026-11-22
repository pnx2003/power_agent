"""Switch the authorized vibecoding DLC allocation at the fixed Beijing deadline."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time
from datetime import datetime
from urllib.parse import parse_qsl

R = Path('/cpfs01/pnx/power_agent')
D = R / 'artifacts/qwen35_evidence_priority_round593_20261114/vibecoding_switch612'
OLD_JOB = 'dlcki737vc25famm'
RESOURCE = 'quotad6ydxm4suq4'
NAME = 'safe-sgl-litellm-vibecoding-20261116-0950'
DUE = datetime.fromisoformat('2026-11-16T01:50:00+00:00').timestamp()

def write(name, value):
    p = D / name
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(p)

def read(name):
    p = D / name
    return json.loads(p.read_text()) if p.exists() else {}

def api(method, path, body=None):
    path, _, query = path.partition('?')
    args = ['aliyun', 'pai-dlc', method, path]
    for key, value in parse_qsl(query):
        args += ['--' + key, value]
    if body is not None:
        args += ['--body', json.dumps(body)]
    result = subprocess.run(args, capture_output=True, text=True, timeout=60)
    if result.returncode:
        raise RuntimeError(result.stderr[:800])
    return json.loads(result.stdout)

def status(phase, **values):
    write('status.json', dict(at=time.time(), phase=phase, due_epoch=DUE,
                              due_beijing='2026-11-16 09:50:00 +08:00',
                              old_job=OLD_JOB, resource_name='vibecoding', **values))

def launch_command():
    return '''#!/bin/bash
set -e
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
python3 - <<'PY'
from pathlib import Path
p = Path("/sgl-workspace/sglang/python/sglang/srt/configs/cohere2_moe.py")
text = p.read_text()
old = "try:\\n    from huggingface_hub.dataclasses import strict\\nexcept ImportError:  # older huggingface_hub\\n\\n    def strict(cls):  # type: ignore[misc]\\n        return cls"
if old in text:
    p.write_text(text.replace(old, "strict = lambda cls: cls"))
elif "strict = lambda cls: cls" not in text:
    print("未匹配到原代码")
PY
rm -rf /tmp/safe_sgl_litellm_venv || true
SAFE_SGL_ENV_FILE=/cpfs01/ning1.ding/.safe_sgl_secrets/litellm.env bash /cpfs01/ning1.ding/personal_scripts/safe_sgl/dlc_start_safe_sgl_litellm.sh
'''

def prepare():
    D.mkdir(exist_ok=True)
    old = api('GET', '/api/v1/jobs/' + OLD_JOB)
    if old['ResourceId'] != RESOURCE or old['ResourceName'] != 'vibecoding':
        raise RuntimeError('The selected DLC job no longer matches vibecoding')
    body = {k: old[k] for k in ['JobType', 'WorkspaceId', 'ResourceId', 'Priority',
                               'JobSpecs', 'Settings', 'UserVpc'] if old.get(k) is not None}
    body.update(DisplayName=NAME, UserCommand=launch_command())
    body['Settings']['Tags'] = dict(CloneFromJobID=OLD_JOB, Purpose='user-authorized-safe-sgl-switch612')
    write('request.json', body)
    (D / 'request.json').chmod(0o600)
    (D / 'launch_safe_sgl.sh').write_text(launch_command())
    subprocess.run(['bash', '-n', str(D / 'launch_safe_sgl.sh')], check=True)
    # Validate the embedded patch without executing it on any installation.
    code = launch_command().split("python3 - <<'PY'\n", 1)[1].split('\nPY\n', 1)[0]
    compile(code, '<scheduled cohere compatibility patch>', 'exec')
    plan = dict(due_epoch=DUE, due_beijing='2026-11-16 09:50:00 +08:00',
                old_job=OLD_JOB, old_job_name=old['DisplayName'], resource_name=old['ResourceName'],
                resource_id=RESOURCE, node_count=sum(s['PodCount'] for s in old['JobSpecs']),
                new_job_name=NAME, launch_script_validated=True,
                stop_before_deadline=False, local_machine_untouched=True)
    write('plan.json', plan)
    return plan

def switch():
    replacement = read('replacement.json')
    if not replacement:
        # Recover a completed create request if the watcher exited before saving its response.
        jobs = api('GET', '/api/v1/jobs?PageSize=100').get('Jobs', [])
        existing = next((j for j in jobs if j.get('DisplayName') == NAME), None)
        if existing:
            replacement = dict(new_job=existing['JobId'], recovered=True)
            write('replacement.json', replacement)
    if not replacement:
        old = api('GET', '/api/v1/jobs/' + OLD_JOB)
        if old['ResourceId'] != RESOURCE:
            raise RuntimeError('Original resource allocation changed')
        if old['Status'] not in ('Stopped', 'Failed', 'Succeeded'):
            status('stopping_old_job')
            api('POST', '/api/v1/jobs/' + OLD_JOB + '/stop')
            return False
        status('creating_safe_sgl_job')
        created = api('POST', '/api/v1/jobs', read('request.json'))
        replacement = dict(new_job=created['JobId'], created_at=time.time())
        write('replacement.json', replacement)
    job = api('GET', '/api/v1/jobs/' + replacement['new_job'])
    status('new_job_running' if job['Status'] == 'Running' else 'new_job_' + job['Status'].lower(),
           new_job=replacement['new_job'], cloud_status=job['Status'])
    return job['Status'] == 'Running'

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare', action='store_true')
    args = parser.parse_args()
    for key in list(os.environ):
        if key.lower() in ('http_proxy', 'https_proxy', 'all_proxy'):
            os.environ.pop(key)
    if args.prepare:
        print(json.dumps(prepare()))
        return
    D.mkdir(exist_ok=True)
    with (D / 'timer.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while time.time() < DUE:
            status('scheduled', seconds_remaining=round(DUE-time.time()))
            time.sleep(min(30, max(.1, DUE-time.time())))
        while True:
            try:
                if switch():
                    break
            except Exception as exc:
                status('retrying_switch', error=type(exc).__name__ + ': ' + str(exc)[:1000])
            time.sleep(30)

if __name__ == '__main__':
    main()
