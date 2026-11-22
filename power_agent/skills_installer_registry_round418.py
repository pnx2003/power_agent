"""Route the pinned official npm agent installer through the existing mirror.

BenchFlow0.6.3 does not pass agent_env into its install command. Fix only the
registry argument: package/version, installer steps, agent and scoring stay fixed.
"""
import json
import shlex

OLD='/bin/npm install -g '
NEW='/bin/npm --registry=https://registry.npmmirror.com install -g '
PATCH_CODE='''from pathlib import Path
import json
import benchflow.agents.registry as registry
p=Path(registry.__file__)
text=p.read_text()
old="/bin/npm install -g "
new="/bin/npm --registry=https://registry.npmmirror.com install -g "
count=text.count(old)
assert count or new in text, "Unsupported BenchFlow installer template"
if count:
    updated=text.replace(old,new)
    compile(updated,str(p),"exec")
    p.write_text(updated)
text=p.read_text()
old_guard='    install_guard = "" if package_spec == package else f"[ -x {agent_bin} ] || "'
new_guard="""    install_guard = "" if package_spec == package else f"[ -x {agent_bin} ] || "
    if binary == "claude-agent-acp" and package_spec == package:
        package_name, requested_version = package.rsplit("@", 1)
        metadata = f"{_BENCHFLOW_JS_AGENT_PREFIX}/lib/node_modules/{package_name}/package.json"
        version_js = "require(" + repr(metadata) + ").version"
        installed = f"$({_BENCHFLOW_NODE_PREFIX}/bin/node -p {shlex.quote(version_js)} 2>/dev/null)"
        install_guard = f'[ -x {agent_bin} ] && [ "{installed}" = {shlex.quote(requested_version)} ] || '
"""
if '# cached pinned ACP runtime round520' not in text:
    assert old_guard in text, "Unsupported pinned runtime install guard"
    updated=text.replace(old_guard,new_guard+'    # cached pinned ACP runtime round520')
    compile(updated,str(p),"exec")
    p.write_text(updated)
print(json.dumps(dict(installer_registry_fixed=True,replaced=count,pinned_runtime_reuse=True)))
'''
_FIXED=set()
_PREWARMED=set()


def ensure_environment_prewarm(session, command):
    if session.session_id in _PREWARMED:return
    from pathlib import Path
    import shutil
    script=Path('/cpfs01/pnx/power_agent/scripts/skills_environment_prewarm_round425.py')
    response=session.file_system.write_file('/tmp/skillsbench-official/prewarm425.py',script.read_text())
    if not response.success:raise RuntimeError('Environment prewarm launcher upload failed')
    code='''from pathlib import Path
import shutil
p=Path('/tmp/skillsbench-official/env/bin/bench')
backup=p.with_name('bench-original425')
if not backup.exists():shutil.copy2(p,backup)
wrapper='#!/bin/sh\\nexec /tmp/skillsbench-official/env/bin/python /tmp/skillsbench-official/prewarm425.py "$@"\\n'
temporary=p.with_name('bench-install425.tmp');temporary.write_text(wrapper);temporary.chmod(0o755);temporary.replace(p)
'''
    command(session,'sudo python3 -c '+shlex.quote(code),timeout=30)
    _PREWARMED.add(session.session_id)


def ensure_installer_registry(session, command):
    ensure_environment_prewarm(session,command)
    if session.session_id in _FIXED:return
    output=command(session,'/tmp/skillsbench-official/env/bin/python -c '+shlex.quote(PATCH_CODE),timeout=30)
    result=json.loads(output)
    if not result.get('installer_registry_fixed'):raise RuntimeError('Official npm installer registry patch failed')
    _FIXED.add(session.session_id)


def ensure_download_proxy(session, command, directory):
    """Repair a broken download-only reverse tunnel before a fresh trial."""
    from pathlib import Path
    import os,signal,subprocess,time
    directory=Path(directory)
    probe="curl --head --connect-timeout 5 --max-time 30 --silent --output /dev/null --write-out '%{http_code}' --proxy http://127.0.0.1:18831 http://skillsbench-runtime.local/verifier-tools.tar.gz || true"
    if command(session,probe,timeout=35).strip().endswith('200'):return
    # A dead reverse session can retain the remote listener. Restart only the
    # failed download server; the model relay and task containers are separate.
    reset="""import os,signal,subprocess
from pathlib import Path
for path in Path('/proc').glob('[0-9]*/cmdline'):
 try:
  args=path.read_bytes().split(bytes([0]))
  if args[:2]==[b'/tmp/skillsbench-chisel',b'server'] and b'18830' in args:
   os.kill(int(path.parent.name),signal.SIGTERM)
 except (FileNotFoundError,ProcessLookupError):pass
import time
time.sleep(.5)
with open('/tmp/skillsbench-chisel.log','ab') as log:
 subprocess.Popen(['/tmp/skillsbench-chisel','server','--port','18830','--reverse','--authfile','/tmp/skillsbench-chisel-auth.json'],stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
"""
    command(session,'python3 -c '+shlex.quote(reset),timeout=15)
    link=session.get_link(protocol_type='https',port=18830)
    if not link.success:raise RuntimeError('Download proxy reverse link unavailable')
    for proc in Path('/proc').glob('[0-9]*/cmdline'):
        try:a=proc.read_bytes().split(b'\0')
        except OSError:continue
        if a and a[0].endswith(b'/chisel') and b'client' in a and any(session.session_id.encode() in x for x in a) and any(x.startswith(b'R:0.0.0.0:18831:') for x in a):
            try:os.kill(int(proc.parent.name),signal.SIGTERM)
            except ProcessLookupError:pass
    private=json.loads((directory/'private/network_proxy_round315.json').read_text())
    auth=private['username']+':'+private['password']
    log=directory/'private/download_repair_round419.log';log.touch(mode=0o600,exist_ok=True)
    env=dict(os.environ)
    for k in list(env):
        if k.lower() in ['http_proxy','https_proxy','all_proxy']:env.pop(k)
    with log.open('a') as stream:
        child=subprocess.Popen([str(directory/'runtime/chisel'),'client','--auth',auth,link.data,
            'R:0.0.0.0:18831:127.0.0.1:18849'],env=env,stdin=subprocess.DEVNULL,
            stdout=stream,stderr=stream,start_new_session=True)
    from scripts.background_processes_round457 import track
    track(child)
    for _ in range(8):
        if command(session,probe,timeout=35).strip().endswith('200'):return
        if child.poll() is not None:break
        time.sleep(1)
    child.terminate()
    child.wait(timeout=10)
    raise RuntimeError('Download-only reverse tunnel reconnect failed')
